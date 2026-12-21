//! One CTA in two schedules with the same numerical choices, TMA service,
//! register layout, instruction offsets and observable memory events.
pub use super::clocks::Sync;
pub use super::sites::*;
pub use super::timeline::Epoch;
pub use verikernel_model::ir::*;
pub use verikernel_model::launch::{placement::Placement, CoreLaunch};
pub use verikernel_model::operational::*;
pub use verikernel_model::satisfaction::general::*;
pub use verimath_model::opspec::{semantics::InputState, OpSpec};
pub use vstd::prelude::*;

verus! {

pub ghost struct Block {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub svc: AsyncService,
    pub c: int,
    pub ctx: Seq<ThreadContext>,
}

impl Block {
    pub open spec fn place(self) -> Placement {
        (self.svc.placements)(self.c)
    }

    pub open spec fn single(self, r: Ring, x: CtaState, y: CtaState, t: int) -> bool {
        cta_step_single_thread(
            &self.s,
            &self.l,
            &self.inp,
            self.place(),
            r.lines,
            self.ctx,
            x,
            y,
            t,
        )
    }

    pub open spec fn warpgroup(self, r: Ring, x: CtaState, y: CtaState, i: nat) -> bool {
        cta_step_warpgroup(&self.l, self.svc, self.c, self.place(), r.lines, x, y, 0, i)
    }

    pub open spec fn step(self, r: Ring, x: CtaState, y: CtaState) -> bool {
        cta_step(
            &self.s,
            &self.l,
            &self.inp,
            self.svc,
            self.c,
            self.place(),
            r.lines,
            self.ctx,
            x,
            y,
        )
    }

    pub open spec fn safe(self, r: Ring, x: CtaState) -> bool {
        cta_state_safe(
            &self.s,
            &self.l,
            &self.inp,
            self.svc,
            self.c,
            self.place(),
            r.lines,
            self.ctx,
            x,
        )
    }

    pub open spec fn extension(self, r: Ring, x: CtaState, tail: Seq<CtaState>) -> bool {
        cta_extension(
            &self.s,
            &self.l,
            &self.inp,
            self.svc,
            self.c,
            self.place(),
            r.lines,
            self.ctx,
            x,
            tail,
        )
    }
}

pub open spec fn advance(t: ThreadState) -> ThreadState {
    spec_with_pc(t, t.pc + 1)
}

pub open spec fn poised(x: CtaState, i: nat) -> bool {
    forall|t: int| 0 <= t < 128 ==> (#[trigger] x.threads[t]).pc == i
}

// Barrier clocks, group counters and retirement metadata can differ.
// Both schedules use the same numerical choice ordinal on every issue.
pub open spec fn common(x: CtaState, y: CtaState) -> bool {
    y == CtaState {
        threads: y.threads,
        vclock: y.vclock,
        barrier_release_clock: y.barrier_release_clock,
        barrier_phase_vclock: y.barrier_phase_vclock,
        smem_last_reads: y.smem_last_reads,
        next_wgmma_group: y.next_wgmma_group,
        pending_wgmmas: y.pending_wgmmas,
        ideal_regs: y.ideal_regs,
        ..x
    }
}

impl Sync {
    pub open spec fn pair(self, x: CtaState, y: CtaState) -> Self {
        Sync { x, y, ..self }
    }

    pub open spec fn aligned(self) -> bool {
        &&& self.valid()
        &&& common(self.x, self.y)
        &&& self.x.threads == self.y.threads && self.x.threads.len() == 128
        &&& self.x.ideal_regs == self.y.ideal_regs
        &&& self.x.pending_wgmmas.len() == 0 && self.x.pending_wgmmas == self.y.pending_wgmmas
        &&& self.x.next_wgmma_group.len() == self.y.next_wgmma_group.len()
    }

    pub proof fn shapes(self)
        requires
            self.valid(),
            common(self.x, self.y),
            cta_state_shapes(self.x, 128),
            self.y.threads.len() == 128,
            self.y.ideal_regs.len() == 128,
            self.y.next_wgmma_group.len() == 1,
        ensures
            cta_state_shapes(self.y, 128),
    {
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] self.y.vclock[t]).len() == 128 by {
            assert(self.e.current(self.x.vclock[t], self.y.vclock[t]));
        }
    }

    pub open spec fn flip(self) -> Self {
        Sync { e: Epoch { a: self.e.b, b: self.e.a }, x: self.y, y: self.x }
    }
}

} // verus!
