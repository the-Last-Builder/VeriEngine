//! Common warpgroup instructions match one for one. Only the scheduled
//! kernel has the two earlier commits and the partial wait.
use super::group_fence::*;
use super::group_frame::*;
use super::group_state::*;
use super::simulation::*;

verus! {

impl Ring {
    pub open spec fn early(self, x: CtaState, i: nat) -> CtaState {
        if i == self.j {
            self.after_wait(x, i)
        } else {
            committed(x, i)
        }
    }
}

impl Change {
    pub proof fn extra_step(self, b: Block, z: Sync, i: nat, u: CtaState)
        requires
            self.valid(),
            self.a.scheduled(),
            self.related(z, i),
            self.a.extra(i),
        ensures
            ({
                let v = self.a.early(z.x, i);
                &&& b.warpgroup(self.a, z.x, u, i) == (u == v)
                &&& self.related(z.pair(v, z.y).renewed(), i + 1)
            }),
    {
        self.poised(z, i);
        if i == self.a.j {
            self.early_wait(b, z);
            self.a.wait_step(b, z.x, u, i);
        } else {
            self.a.classify(i);
            self.a.commit_step(b, z.x, u, i);
            self.early_commit(z, i);
        }
    }

    pub open spec fn paired_step(
        self,
        b: Block,
        z: Sync,
        u: CtaState,
        pc: nat,
        p: (CtaState, Epoch, nat),
    ) -> bool {
        let (v, e, k) = p;
        b.warpgroup(self.b, z.y, v, pc) && self.synced(Sync { e, x: u, y: v }, k)
    }

    pub proof fn match_group(self, b: Block, z: Sync, u: CtaState, i: nat, pc: nat)
        requires
            self.valid(),
            self.related(z, i),
            !self.a.extra(pc),
            b.warpgroup(self.a, z.x, u, pc),
            i != 0 ==> poised(z.y, i),
        ensures
            exists|p: (CtaState, Epoch, nat)| #[trigger] self.paired_step(b, z, u, pc, p),
    {
        let r = self.a;
        let s = self.b;
        let x = z.x;
        let y = z.y;
        b.scope(r, x, u, 0, pc);
        r.classify(pc);
        assert(x.threads[0].pc == pc);
        if i == 0 {
            assert(!r.inside(pc));
            assert(pc + 1 == r.entry());
            self.fence(b, z, u, pc);
            assert(self.paired_step(b, z, u, pc, (fenced(y, pc), z.e, pc + 1)));
            return;
        }
        assert(r.follows(pc, i));
        assert(pc == i);
        assert(self.synced(z, i));
        if r.issue(i) {
            let g = Group { b, d: self, z, u, pc };
            g.transfer();
            assert(self.paired_step(b, z, u, pc, (g.result(), z.e, i + 1)));
        } else if i + 1 == r.k {
            s.classify(i);
            let v = committed(y, i);
            r.commit_step(b, x, u, i);
            s.commit_step(b, y, v, i);
            self.final_commit(z, i);
            assert(self.paired_step(b, z, u, pc, (v, z.e, i + 1)));
        } else {
            assert(i == r.k);
            let v = s.drained(y);
            r.wait_step(b, x, u, i);
            s.wait_step(b, y, v, i);
            self.drain(b, z);
            assert(self.paired_step(b, z, u, pc, (v, z.pair(u, v).renewed().e, 0)));
        }
    }
}

} // verus!
