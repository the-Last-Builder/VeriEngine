//! Entry to a collective region from arbitrary per-lane preparation.
//! The two schedules meet at the same fence with identical branch histories.
use super::collective_times::*;
use super::group_state::*;
use super::inflight::*;
use super::simulation::*;

verus! {

pub open spec fn fenced(x: CtaState, i: nat) -> CtaState {
    CtaState {
        wgmma_seen_fence: x.wgmma_seen_fence.update(0, true),
        wgmma_unfenced_f: x.wgmma_unfenced_f.update(0, Set::empty()),
        wgmma_unfenced_r: x.wgmma_unfenced_r.update(0, Set::empty()),
        ..advance_all(x, i)
    }
}

pub open spec fn converged(x: CtaState, i: nat) -> bool {
    forall|t: int|
        0 <= t < 128 ==> (#[trigger] x.threads[t]).pc == i && x.wg_branch_history[t]
            == x.wg_branch_history[0]
}

proof fn joined_width(x: CtaState, n: int)
    requires
        cta_state_shapes(x, 128),
        0 < n <= 128,
    ensures
        vclock_join_range(x.vclock, 0, n, 128).len() == 128,
    decreases n,
{
    if n > 1 {
        joined_width(x, n - 1);
    }
    assert(x.vclock[n - 1].len() == 128);
}

impl Ring {
    #[verifier::rlimit(18)]
    proof fn fence_transition(self, b: Block, x: CtaState, u: CtaState, i: nat)
        requires
            self.valid(),
            i + 1 == self.entry(),
            cta_state_shapes(x, 128),
        ensures
            b.warpgroup(self, x, u, i) <==> converged(x, i) && u == fenced(x, i),
    {
        self.classify(i);
        assert(self.lines[i as int] == (FlatPtxLine::Inst { inst: KernelInst::WgmmaFence }));
        assert(x.threads.subrange(0, 128) =~= x.threads);
        reveal(cta_step_warpgroup);
        if b.warpgroup(self, x, u, i) {
            assert(u.threads =~= registers(x, i));
            assert(u.vclock =~= clocks(x));
            assert(u.tma_acquired =~= acquired(x));
            assert(u == fenced(x, i));
            assert forall|t: int| 0 <= t < 128 implies (#[trigger] x.threads[t]).pc == i
                && x.wg_branch_history[t] == x.wg_branch_history[0] by {
                assert(x.threads.subrange(0, 128)[t].pc == i);
                assert(x.wg_branch_history[0 + t] == x.wg_branch_history[0]);
            }
        }
        if converged(x, i) {
            let w = x.threads.subrange(0, 128);
            let leader = 0int;
            assert forall|t: int| 0 <= t < 128 implies (#[trigger] w[t]).pc == i
                && x.wg_branch_history[leader + t] == x.wg_branch_history[leader] by {
                assert(x.threads[t].pc == i);
            }
            let post = fenced(x, i);
            assert(cta_step_warpgroup(&b.l, b.svc, b.c, b.place(), self.lines, x, post, 0, i));
        }
    }

    proof fn acquire(self, x: CtaState, i: nat)
        requires
            self.valid(),
            i + 1 == self.entry(),
            cta_state_shapes(x, 128),
            x.pending_wgmmas.len() == 0,
            converged(x, i),
        ensures
            self.active(fenced(x, i), i + 1),
            poised(fenced(x, i), i + 1),
            fenced(x, i).vclock == collective_clock(x, true),
            cta_state_shapes(fenced(x, i), 128),
    {
        let u = fenced(x, i);
        joined_width(x, 128);
        assert(u.vclock =~= collective_clock(x, true));
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] u.wg_branch_history[t])
            == u.wg_branch_history[0] by {
            assert(x.threads[t].pc == i);
        }
        assert(uniform(u));
        assert(poised(u, i + 1));
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] u.vclock[t]).len() == 128 by {
            assert(u.vclock[t] == u.vclock[0]);
        }
    }
}

impl Change {
    pub proof fn fence(self, b: Block, z: Sync, u: CtaState, i: nat)
        requires
            self.valid(),
            self.exterior(z),
            i + 1 == self.a.entry(),
            b.warpgroup(self.a, z.x, u, i),
        ensures
            self.synced(z.pair(u, fenced(z.y, i)), i + 1),
            b.warpgroup(self.b, z.y, fenced(z.y, i), i),
    {
        let x = z.x;
        let y = z.y;
        let v = fenced(y, i);
        self.a.fence_transition(b, x, u, i);
        self.b.fence_transition(b, y, v, i);
        self.a.acquire(x, i);
        self.b.acquire(y, i);
        z.collective(true);
        assert(u.threads =~= v.threads);
        assert(u.tma_acquired =~= v.tma_acquired);
        assert(registers_agree(u, v, Set::empty()));
        assert(self.preserved(z.pair(u, v)));
    }
}

} // verus!
