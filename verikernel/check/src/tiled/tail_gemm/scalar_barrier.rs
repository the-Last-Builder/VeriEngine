//! Per-thread barrier transitions use the same target, generation and
//! parity choice in both executions. Only the saved clock values can differ.
use super::barrier_times::*;
use super::scalar_frame::*;
use super::scalar_issue::*;
use super::simulation::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;

verus! {

impl Single {
    pub open spec fn address(self, a: MbarTarget) -> int {
        resolve_mbar_target(&self.b.l, self.b.place(), self.z.x.threads[self.t], a)->Some_0
    }

    #[verifier::rlimit(35)]
    proof fn initialize(self)
        requires
            self.valid(),
            self.framed(),
            self.line() is Inst,
            self.line()->Inst_inst is MbarrierInit,
        ensures
            self.matches(self.copy(self.z.y)),
    {
        let x = self.z.x;
        let y = self.z.y;
        let inst = self.line()->Inst_inst;
        let address = self.address(inst->MbarrierInit_target);
        let value = phase::start(address, inst->MbarrierInit_expected_arrivals as nat);
        reveal(cta_step_single_thread);
        assert(!(spec_step(self.d.a.lines, self.b.ctx[self.t], x.threads[self.t]) is Next));
        assert(!x.barriers.dom().contains(address));
        self.z.init(self.t, address, value);
        self.copied(y);
    }

    #[verifier::rlimit(35)]
    proof fn release(self)
        requires
            self.valid(),
            self.framed(),
            self.line() is Inst,
            self.line()->Inst_inst is FenceMbarrierInitReleaseCluster,
        ensures
            self.matches(self.copy(super::barrier_times::fence(self.z.y, self.t))),
    {
        self.z.fence(self.t);
        reveal(cta_step_single_thread);
        assert(!(spec_step(self.d.a.lines, self.b.ctx[self.t], self.z.x.threads[self.t]) is Next));
        self.copied(super::barrier_times::fence(self.z.y, self.t));
    }

    #[verifier::rlimit(40)]
    proof fn arrival(self, a: MbarTarget)
        requires
            self.valid(),
            self.framed(),
            self.line() is Inst,
            match self.line()->Inst_inst {
                KernelInst::MbarrierArrive { target }
                | KernelInst::MbarrierArriveExpectTx { target, .. } => target == a,
                _ => false,
            },
        ensures
            exists|v: CtaState| #[trigger] self.matches(v),
    {
        let x = self.z.x;
        let y = self.z.y;
        let t = self.t;
        let addr = self.address(a);
        let k = (addr, x.barriers[addr].generation);
        let time = arrive(y, t, k);
        reveal(cta_step_single_thread);
        assert(!(spec_step(self.d.a.lines, self.b.ctx[t], x.threads[t]) is Next));
        assert(barrier_visible_to(x, t, addr));
        self.z.visible(t, addr);
        self.z.merge_phase(t, k);
        assert(self.u.barriers.dom() =~= x.barriers.dom());
        self.copied(time);
        assert(self.matches(self.copy(time)));
    }

    #[verifier::rlimit(50)]
    proof fn wait_parity(self)
        requires
            self.valid(),
            self.framed(),
            self.line() is Inst,
            self.line()->Inst_inst is MbarrierWaitParity,
        ensures
            exists|v: CtaState| #[trigger] self.matches(v),
    {
        let x = self.z.x;
        let y = self.z.y;
        let t = self.t;
        let addr = self.address(self.line()->Inst_inst->MbarrierWaitParity_target);
        let cursor = if x.consumer_cursor[t].dom().contains(addr) {
            x.consumer_cursor[t][addr]
        } else {
            0nat
        };
        let k = (addr, cursor);
        let z = self.z.updated(t, receive(x, t, k), receive(y, t, k));
        reveal(cta_step_single_thread);
        assert(!(spec_step(self.d.a.lines, self.b.ctx[t], x.threads[t]) is Next));
        assert(barrier_visible_to(x, t, addr));
        self.z.visible(t, addr);
        self.z.merge_phase(t, k);
        assert(self.u.barriers.dom() =~= x.barriers.dom());
        assert(z.x.vclock[t][t] > x.vclock[t][t]);
        if self.u.vclock == x.vclock {
            self.copied(y);
            assert(self.matches(self.copy(y)));
        } else {
            self.copied(z.y);
            assert(self.matches(self.copy(z.y)));
        }
    }

    pub proof fn transfer(self)
        requires
            self.valid(),
        ensures
            exists|v: CtaState| #[trigger] self.matches(v),
            self.d.a.legal(self.u),
            self.d.a.outside(self.u),
    {
        self.frame();
        if !clock_site(self.line()) {
            self.scalar_issue();
            assert(self.matches(self.copy(self.z.y)));
        } else {
            match self.line()->Inst_inst {
                KernelInst::MbarrierArrive { target }
                | KernelInst::MbarrierArriveExpectTx { target, .. } => self.arrival(target),
                KernelInst::MbarrierInit { .. } => {
                    self.initialize();
                    assert(self.matches(self.copy(self.z.y)));
                },
                KernelInst::MbarrierWaitParity { .. } => self.wait_parity(),
                _ => {
                    self.release();
                    assert(self.matches(self.copy(super::barrier_times::fence(self.z.y, self.t))));
                },
            }
        }
    }
}

} // verus!
