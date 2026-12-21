//! Transport scalar computation, event production and TMA issue. Neither
//! the collective's extra tick nor its position changes a memory operand.
use super::scalar_frame::*;
use super::simulation::*;

verus! {

pub open spec fn clock_site(l: FlatPtxLine) -> bool {
    match l {
        FlatPtxLine::Inst { inst } => inst is MbarrierInit || inst is MbarrierArrive
            || inst is MbarrierArriveExpectTx || inst is MbarrierWaitParity
            || inst is FenceMbarrierInitReleaseCluster,
        _ => false,
    }
}

impl Single {
    pub proof fn visibility(self)
        requires
            self.valid(),
        ensures
            ({
                let x = self.z.x;
                let y = self.z.y;
                let t = self.t;
                &&& forall|a: int|
                    barrier_visible_to(x, t, a) ==> #[trigger] barrier_visible_to(y, t, a)
                &&& forall|a: int|
                    smem_byte_writable(x.vclock[t], x.tma_acquired[t], x, a, true)
                        ==> #[trigger] smem_byte_writable(
                        y.vclock[t],
                        y.tma_acquired[t],
                        y,
                        a,
                        true,
                    )
            }),
    {
        let x = self.z.x;
        let y = self.z.y;
        let t = self.t;
        assert forall|a: int| barrier_visible_to(x, t, a) implies #[trigger] barrier_visible_to(
            y,
            t,
            a,
        ) by {
            self.z.visible(t, a);
        }
        assert forall|a: int|
            smem_byte_writable(
                x.vclock[t],
                x.tma_acquired[t],
                x,
                a,
                true,
            ) implies #[trigger] smem_byte_writable(y.vclock[t], y.tma_acquired[t], y, a, true) by {
            self.z.writable(t, a);
        }
    }

    #[verifier::rlimit(45)]
    pub proof fn scalar_issue(self)
        requires
            self.valid(),
            self.framed(),
            !clock_site(self.line()),
        ensures
            self.matches(self.copy(self.z.y)),
    {
        let x = self.z.x;
        let y = self.z.y;
        let b = self.b;
        let d = self.d;
        let t = self.t;
        let i = self.pc();
        let v = self.copy(y);
        d.a.classify(i);
        d.step(b.ctx[t], x.threads[t], x.events[t].len());
        d.history(i as int, CollectiveScope::Block);
        d.history(i as int, CollectiveScope::Warp);
        d.history(i as int, CollectiveScope::Warpgroup);
        self.visibility();
        reveal(cta_step_single_thread);
        assert(self.z.pair(self.u, v).valid());
        self.copied(y);
        assert(b.single(d.b, y, v, t));
    }
}

} // verus!
