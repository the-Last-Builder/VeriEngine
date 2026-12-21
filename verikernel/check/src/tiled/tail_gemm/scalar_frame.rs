//! Frame conditions shared by ordinary instructions and TMA producer steps.
use super::simulation::*;

verus! {

pub ghost struct Single {
    pub b: Block,
    pub d: Change,
    pub z: Sync,
    pub u: CtaState,
    pub t: int,
}

impl Single {
    pub open spec fn pc(self) -> nat {
        self.z.x.threads[self.t].pc
    }

    pub open spec fn line(self) -> FlatPtxLine {
        self.d.a.at(self.pc())
    }

    pub open spec fn valid(self) -> bool {
        &&& self.b.ctx.len() == 128 && self.d.valid()
        &&& self.d.exterior(self.z)
        &&& self.d.a.legal(self.z.x) && cta_state_shapes(self.z.x, 128)
        &&& 0 <= self.t < 128 && !self.d.a.inside(self.pc())
        &&& self.b.single(self.d.a, self.z.x, self.u, self.t)
    }

    pub open spec fn framed(self) -> bool {
        let x = self.z.x;
        let u = self.u;
        let t = self.t;
        &&& self.pc() < self.d.a.lines.len()
        &&& self.line() == self.d.b.at(self.pc())
        &&& x.threads[t] == self.z.y.threads[t]
        &&& u.threads == x.threads.update(t, u.threads[t])
        &&& self.d.a.outside(u) && u.pending_wgmmas.len() == 0 && u.next_wgmma_group
            == x.next_wgmma_group
        &&& self.d.a.legal(u)
    }

    #[verifier::rlimit(50)]
    pub proof fn frame(self)
        requires
            self.valid(),
        ensures
            self.framed(),
    {
        let x = self.z.x;
        let b = self.b;
        let u = self.u;
        let t = self.t;
        let r = self.d.a;
        let pc = self.pc();
        let th = x.threads[t];
        self.d.step(b.ctx[t], th, x.events[t].len());
        assert(self.z.y.threads[t] == th);
        reveal(cta_step_single_thread);
        assert(pc < r.lines.len());
        r.classify(pc);
        assert(self.line() == self.d.b.at(pc));
        assert(u.threads == x.threads.update(t, u.threads[t]));
        if pc + 1 == r.entry() {
            assert(!(spec_step(r.lines, b.ctx[t], th) is Next));
            assert(false);
        }
        assert(!r.inside(u.threads[t].pc));
        assert forall|i: int| 0 <= i < 128 implies !r.inside((#[trigger] u.threads[i]).pc) by {
            if i != t {
                assert(u.threads[i] == x.threads[i]);
            }
        }
        assert forall|k: int| 0 <= k < u.pending_loads.len() implies (
        #[trigger] u.pending_loads[k]).issuer < 128 by {
            if k < x.pending_loads.len() {
                assert(u.pending_loads[k] == x.pending_loads[k]);
            } else {
                assert(u.pending_loads[k].issuer == t);
            }
        }
        assert(r.outside(u));
    }

    /// Transport the changed thread and shared values, retaining the target
    /// execution's timestamps for locations unaffected by this instruction.
    pub open spec fn copy(self, time: CtaState) -> CtaState {
        let u = self.u;
        CtaState {
            threads: self.z.y.threads.update(self.t, u.threads[self.t]),
            vclock: time.vclock,
            barrier_phase_vclock: time.barrier_phase_vclock,
            barrier_release_clock: time.barrier_release_clock,
            smem_last_reads: time.smem_last_reads,
            next_wgmma_group: self.z.y.next_wgmma_group,
            ..u
        }
    }

    pub open spec fn matches(self, v: CtaState) -> bool {
        self.b.single(self.d.b, self.z.y, v, self.t) && self.z.pair(self.u, v).aligned()
    }

    pub proof fn copied(self, time: CtaState)
        requires
            self.valid(),
            self.framed(),
            self.z.pair(self.u, self.copy(time)).valid(),
        ensures
            self.z.pair(self.u, self.copy(time)).aligned(),
    {
        let v = self.copy(time);
        let z = self.z;
        assert(v.threads == self.u.threads);
    }
}

} // verus!
