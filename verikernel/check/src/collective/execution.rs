//! Assemble the replayed private states and committed memory events into
//! the same execution used for the coherence and delivery proofs.
use super::causality::*;
use super::history::*;
use super::image::*;
use super::replay::*;
use super::trace::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::footprint::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub ghost struct Group {
    pub a: Scene,
    pub programs: Seq<KernelProgram>,
}

pub ghost struct Replay {
    pub group: Group,
    pub rows: Seq<Prefix>,
}

impl Group {
    pub open spec fn thread(self, r: int) -> Thread {
        let prog = self.programs[r];
        Thread { a: self.a, rank: r, prog, ln: kernel_lines(&prog) }
    }

    pub open spec fn valid(self) -> bool {
        &&& self.a.valid() && self.programs.len() == self.a.n()
        &&& forall|r: int| 0 <= r < self.a.n() ==> #[trigger] self.thread(r).valid()
    }
}

impl Replay {
    pub open spec fn valid(self) -> bool {
        &&& self.group.valid() && self.rows.len() == self.group.a.n()
        &&& forall|r: int|
            0 <= r < self.rows.len() ==> returned(self.group.thread(r), #[trigger] self.rows[r])
    }

    pub open spec fn history(self) -> History {
        History {
            a: self.group.a,
            logs: Seq::new(self.rows.len(), |r: int| self.rows[r].log),
            tags: |_| 0nat,
        }
    }

    pub open spec fn run(self) -> SysExecution {
        let a = self.group.a;
        let n = self.rows.len();
        let h = self.history().h();
        SysExecution {
            h,
            programs: self.group.programs,
            lines: Seq::new(n, |r: int| self.group.thread(r).ln),
            contexts: Seq::new(n, |r: int| seq![a.context(r)]),
            states: Seq::new(n, |r: int| seq![self.rows[r].states()]),
            traces: Seq::new(n, |r: int| seq![Seq::new(h[r][0].len(), |i: int| h[r][0][i].event)]),
            init: a.init(),
            threads: 1,
            barriers: no_bars(),
        }
    }
}

proof fn trace(u: Replay)
    requires
        u.valid(),
    ensures
        trace_faithful(u.run().h, u.run().lines, u.run().traces),
{
    reveal(Prefix::faithful);
    reveal(trace_faithful);
    let run = u.run();
    let h = run.h;
    assert forall|r: int, t: int| 0 <= r < h.len() && 0 <= t < h[r].len() implies {
        let events = #[trigger] h[r][t];
        &&& events.len() == run.traces[r][t].len()
        &&& forall|i: int|
            0 <= i < events.len() ==> {
                let x = #[trigger] events[i];
                let pc = x.event.pc as int;
                &&& x.event == run.traces[r][t][i]
                &&& pc < run.lines[r].len()
                &&& run.lines[r][pc] matches FlatPtxLine::Inst { inst } && x.order
                    == word::spec_sys_order(inst)
                &&& forall|j: int|
                    i < j < events.len() ==> x.event.step_index < (
                    #[trigger] events[j]).event.step_index
            }
    } by {
        let z = u.rows[r];
        let a = u.group.a;
        let events = h[r][t];
        assert(t == 0 && z.log.len() == events.len());
        assert forall|i: int| 0 <= i < events.len() implies {
            let x = #[trigger] events[i];
            &&& x == z.log[i].access(a, r)
            &&& u.group.thread(r).fields(z.log[i], z.past[z.log[i].step as int])
            &&& forall|j: int|
                i < j < events.len() ==> x.event.step_index < (
                #[trigger] events[j]).event.step_index
        } by {
            assert forall|j: int| i < j < events.len() implies events[i].event.step_index < (
            #[trigger] events[j]).event.step_index by {
                assert(z.log[i].step < z.log[j].step);
            }
        }
    }
}

proof fn barriers(u: Replay)
    requires
        u.valid(),
    ensures
        barriers_faithful(u.run().lines, u.run().states, u.run().threads, u.run().barriers),
{
    reveal(Prefix::faithful);
    reveal(barriers_faithful);
    let run = u.run();
    assert forall|r: int, t: int, k: nat|
        0 <= r < run.lines.len() && 0 <= t < run.states[r].len() && k + 1
            < run.states[r][t].len() implies !is_bar_sync_at(
        run.lines[r],
        #[trigger] run.states[r][t][k as int],
    ) by {
        let z = u.rows[r];
        assert(t == 0 && k < z.past.len());
        assert(!is_bar_sync_at(u.group.thread(r).ln, z.past[k as int]));
    }
}

proof fn states(u: Replay)
    requires
        u.valid(),
    ensures
        states_faithful(u.run()),
{
    hide(spec_step);
    reveal(Prefix::faithful);
    reveal(states_faithful);
    let a = u.group.a;
    let run = u.run();
    lemma_init(a);
    assert forall|r: int, t: int| 0 <= r < run.lines.len() && 0 <= t < run.states[r].len() implies {
        let ln = run.lines[r];
        let ctx = run.contexts[r][t];
        let st = #[trigger] run.states[r][t];
        let tr = run.traces[r][t];
        &&& st.len() > 0
        &&& spec_same_private(st[0], spec_initial_state_for_program(&run.programs[r], run.init))
        &&& forall|k: nat|
            k + 1 < st.len() ==> #[trigger] sys_step_valid(
                ln,
                ctx,
                st[k as int],
                st[(k + 1) as int],
            )
        &&& spec_mem_well_formed(st.last().mem)
        &&& !(spec_step(ln, ctx, st.last()) is Faulted)
        &&& forall|i: int|
            0 <= i < tr.len() ==> {
                let e = #[trigger] tr[i];
                e.step_index + 1 < st.len() && sys_step_event(
                    ln,
                    ctx,
                    st[e.step_index as int],
                    e.step_index,
                ) == Some(e)
            }
        &&& forall|k: nat|
            k + 1 < st.len() && (#[trigger] sys_step_event(ln, ctx, st[k as int], k)) is Some
                ==> exists|i: int| 0 <= i < tr.len() && (#[trigger] tr[i]).step_index == k
    } by {
        let z = u.rows[r];
        let st = run.states[r][t];
        let tr = run.traces[r][t];
        let ln = run.lines[r];
        let ctx = run.contexts[r][t];
        assert(t == 0 && st == z.states() && tr.len() == z.log.len());
        assert(st.last() == z.st);
        assert forall|k: nat| k + 1 < st.len() implies #[trigger] sys_step_valid(
            ln,
            ctx,
            st[k as int],
            st[(k + 1) as int],
        ) by {
            assert(st[k as int] == z.past[k as int]);
        }
        assert forall|i: int| 0 <= i < tr.len() implies {
            let e = #[trigger] tr[i];
            e.step_index + 1 < st.len() && sys_step_event(
                ln,
                ctx,
                st[e.step_index as int],
                e.step_index,
            ) == Some(e)
        } by {
            let e = z.log[i];
            assert(tr[i] == e.access(a, r).event);
            assert(st[e.step as int] == z.past[e.step as int]);
        }
        assert forall|k: nat|
            k + 1 < st.len() && (#[trigger] sys_step_event(
                ln,
                ctx,
                st[k as int],
                k,
            )) is Some implies exists|i: int|
            0 <= i < tr.len() && (#[trigger] tr[i]).step_index == k by {
            assert(st[k as int] == z.past[k as int]);
            let i = choose|i: int| 0 <= i < z.log.len() && (#[trigger] z.log[i]).step == k;
            assert(tr[i].step_index == k);
        }
    }
}

pub proof fn build(g: Group) -> (u: Replay)
    requires
        g.valid(),
    ensures
        u.group == g,
        u.valid(),
        u.history().valid(),
        execution_consistent(u.run()),
{
    let n = g.programs.len();
    assert forall|r: int| #![trigger g.thread(r)] 0 <= r < n implies exists|z: Prefix| #[trigger]
        returned(g.thread(r), z) by {
        let z = execute(g.thread(r));
        assert(returned(g.thread(r), z));
    }
    let u = Replay {
        group: g,
        rows: Seq::new(n, |r: int| choose|z: Prefix| #[trigger] returned(g.thread(r), z)),
    };
    assert(u.valid());
    assert(u.history().valid());
    states(u);
    barriers(u);
    trace(u);
    consistent(u.history());
    u
}

} // verus!
