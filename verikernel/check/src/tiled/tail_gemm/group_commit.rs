//! Committing a group tags exactly the uncommitted operations. The first
//! tag survives the second commit, so the early wait can retire its prefix.
use super::group_state::*;
use super::inflight::*;
use super::simulation::*;

verus! {

impl Ring {
    pub proof fn tag(self, x: CtaState, i: nat)
        requires
            self.valid(),
            self.active(x, i),
            cta_state_shapes(x, 128),
            self.at(i) == commit(),
        ensures
            self.active(committed(x, i), i + 1),
            poised(committed(x, i), i + 1),
            cta_state_shapes(committed(x, i), 128),
            forward(x.pending_wgmmas, committed(x, i).pending_wgmmas),
    {
        self.classify(i);
        synchronize(x, i);
        let q = x.pending_wgmmas;
        let n = x.next_wgmma_group[0];
        let a = tagged(x);
        assert(q.len() > 0);
        let h = q.len() as int - 1;
        assert(q[h] == q.last());
        assert(q[h].group_id is None);
        assert(a[h] == a.last());
        assert(a.last() == (PendingWgmma { group_id: Some(n), ..q.last() }));
        assert forall|k: int| 0 <= k < a.len() implies self.item(#[trigger] a[k], n + 1)
            && a[k].group_id is Some by {
            assert(self.item(q[k], n));
        }
        if i + 3 == self.j {
            assert(h == 0);
        }
        if i + 1 == self.j {
            assert(a[0] == q[0]);
        }
        assert(self.occupancy(a, n + 1, i + 1));
        assert(self.queue(a, n + 1, i + 1));
        assert(poised(committed(x, i), i + 1));
    }

    #[verifier::rlimit(22)]
    pub proof fn commit_step(self, b: Block, x: CtaState, u: CtaState, i: nat)
        requires
            self.valid(),
            self.active(x, i),
            cta_state_shapes(x, 128),
            poised(x, i),
            self.at(i) == commit(),
        ensures
            b.warpgroup(self, x, u, i) <==> u == committed(x, i),
    {
        synchronize(x, i);
        assert(x.threads.subrange(0, 128) =~= x.threads);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] x.threads[t]).pc == i
            && x.wg_branch_history[t] == x.wg_branch_history[0] by {}
        reveal(cta_step_warpgroup);
        assert(b.warpgroup(self, x, committed(x, i), i));
    }
}

// A reference suffix may visit one or two neutral instruction slots after
// the scheduled warpgroup has already committed or retired a group.
impl Change {
    pub proof fn delayed(self, z: Sync, i: nat)
        requires
            self.valid(),
            self.a.scheduled(),
            self.related(z, i),
            self.a.extra(i),
        ensures
            self.b.active(z.y, i + 1),
    {
        let r = self.b;
        let x = z.y;
        assert(r.active(x, i));
        assert forall|t: int| 0 <= t < 128 implies r.follows(
            (#[trigger] x.threads[t]).pc,
            i + 1,
        ) by {
            assert(r.follows(x.threads[t].pc, i));
        }
    }

    pub proof fn early_commit(self, z: Sync, i: nat)
        requires
            self.valid(),
            self.a.scheduled(),
            self.related(z, i),
            self.a.extra(i),
            i != self.a.j,
        ensures
            self.related(z.pair(committed(z.x, i), z.y).renewed(), i + 1),
    {
        self.poised(z, i);
        self.delayed(z, i);
        let x = z.x;
        let y = z.y;
        let u = committed(x, i);
        self.a.classify(i);
        self.a.tag(x, i);
        synchronize(x, i);
        z.renew(true, false);
        let s = z.pair(u, y).renewed();
        assert(s.e == z.with_rows(clocks(x), y.vclock).renewed().e);
        let ids = self.a.ids();
        assert forall|t: int| 0 <= t < 128 implies {
            &&& lane_agrees(#[trigger] u.threads[t], y.threads[t], ids)
            &&& outside_ids(u.ideal_regs[t], y.ideal_regs[t], ids)
        } by {
            assert(lane_agrees(x.threads[t], y.threads[t], ids));
            assert(outside_ids(x.ideal_regs[t], y.ideal_regs[t], ids));
        }
        assert(self.preserved(s));
    }

    pub proof fn final_commit(self, z: Sync, i: nat)
        requires
            self.valid(),
            self.synced(z, i),
            i + 1 == self.a.k,
        ensures
            self.synced(z.pair(committed(z.x, i), committed(z.y, i)), i + 1),
    {
        let x = z.x;
        let y = z.y;
        self.a.classify(i);
        self.b.classify(i);
        self.a.tag(x, i);
        self.b.tag(y, i);
        synchronize(x, i);
        synchronize(y, i);
        z.collective(true);
        super::group_results::advance_registers(x, y, i, self.a.ids(), false);
        let a = committed(x, i);
        let b = committed(y, i);
        assert(self.preserved(z.pair(a, b)));
    }
}

} // verus!
