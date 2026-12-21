//! Wait with limit one retires the first of the two committed groups.
//! The latest result remains available to the next accumulating issue.
use super::collective_times::*;
use super::group_retire::*;
use super::group_state::*;
use super::inflight::*;
use super::simulation::*;

verus! {

impl Ring {
    pub open spec fn limit(self, i: nat) -> u32 {
        if i == self.j {
            1u32
        } else {
            0u32
        }
    }

    pub open spec fn cutoff(self, x: CtaState, i: nat) -> nat {
        (x.next_wgmma_group[0] - self.limit(i)) as nat
    }

    pub open spec fn after_wait(self, x: CtaState, i: nat) -> CtaState {
        waited(x, i, self.cutoff(x, i))
    }

    pub open spec fn waits(self, i: nat) -> bool {
        i == self.k || i == self.j && self.scheduled()
    }

    #[verifier::rlimit(30)]
    pub proof fn wait_step(self, b: Block, x: CtaState, u: CtaState, i: nat)
        requires
            self.valid(),
            self.active(x, i),
            cta_state_shapes(x, 128),
            poised(x, i),
            self.waits(i),
        ensures
            b.warpgroup(self, x, u, i) <==> u == self.after_wait(x, i),
            cta_state_shapes(self.after_wait(x, i), 128),
            uniform(self.after_wait(x, i)),
            poised(self.after_wait(x, i), i + 1),
            registers_agree(x, self.after_wait(x, i), self.ids()),
    {
        let n = self.cutoff(x, i);
        let p = x.pending_wgmmas;
        let v = writeback(x, p, n);
        let w = self.after_wait(x, i);
        self.impact(x, p, n);
        synchronize(x, i);
        assert(w.threads == registers(v, i));
        assert forall|t: int| 0 <= t < 128 implies {
            &&& lane_agrees(#[trigger] x.threads[t], w.threads[t], self.ids())
            &&& outside_ids(x.ideal_regs[t], w.ideal_regs[t], self.ids())
        } by {
            assert(lane_agrees(x.threads[t], v.threads[t], self.ids()));
            assert(outside_ids(x.ideal_regs[t], v.ideal_regs[t], self.ids()));
            assert(w.threads[t] == spec_with_pc(v.threads[t], i + 1));
        }
        assert(poised(w, i + 1));
        assert(uniform(w));
        self.classify(i);
        let limit = self.limit(i);
        assert(self.lines[i as int] == (FlatPtxLine::Inst {
            inst: KernelInst::WgmmaWaitGroup { max_pending: limit },
        }));
        assert(n == if x.next_wgmma_group[0] > limit {
            (x.next_wgmma_group[0] - limit) as nat
        } else {
            0nat
        });
        assert(x.threads.subrange(0, 128) =~= x.threads);
        assert forall|t: int| 0 <= t < 128 implies (#[trigger] x.threads[t]).pc == i
            && x.wg_branch_history[t] == x.wg_branch_history[0] by {}
        assert(w.vclock[0][0] == joined(x)[0] + 1);
        reveal(cta_step_warpgroup);
        assert(b.warpgroup(self, x, w, i));
    }

    pub proof fn retain(self, x: CtaState)
        requires
            self.valid(),
            self.scheduled(),
            self.active(x, self.j),
        ensures
            ({
                let q = x.pending_wgmmas;
                let r = self.after_wait(x, self.j).pending_wgmmas;
                let n = x.next_wgmma_group[0];
                &&& q.len() == 2
                &&& wgmma_is_retired(q[0], 0, self.cutoff(x, self.j))
                &&& !wgmma_is_retired(q[1], 0, self.cutoff(x, self.j))
                &&& r == seq![q[1]]
                &&& self.queue(r, n, self.j + 1)
                &&& forward(q, r)
            }),
    {
        reveal(Seq::filter);
        let i = self.j;
        let q = x.pending_wgmmas;
        let n = x.next_wgmma_group[0];
        let c = self.cutoff(x, i);
        assert(q.len() == 2 && n >= 2);
        assert(q.last() == q[1]);
        assert(q.drop_last().last() == q[0]);
        assert(self.item(q[0], n));
        assert(self.item(q[1], n));
        assert(wgmma_is_retired(q[0], 0, c));
        assert(!wgmma_is_retired(q[1], 0, c));
        let keep = |p: PendingWgmma| !wgmma_is_retired(p, 0, c);
        assert(q.drop_last().drop_last().filter(keep).len() == 0);
        assert(q.drop_last().filter(keep).len() == 0);
        let r = self.after_wait(x, i).pending_wgmmas;
        assert(r =~= seq![q[1]]);
        assert(r.last() == q[1]);
        assert forall|h: int| 0 <= h < r.len() implies self.item(#[trigger] r[h], n) by {
            assert(r[h] == q[1]);
        }
    }
}

pub proof fn transitive(x: CtaState, y: CtaState, z: CtaState, d: Set<u32>)
    requires
        registers_agree(x, y, d),
        registers_agree(x, z, d),
    ensures
        registers_agree(y, z, d),
{
    assert forall|t: int| 0 <= t < 128 implies {
        &&& lane_agrees(#[trigger] y.threads[t], z.threads[t], d)
        &&& outside_ids(y.ideal_regs[t], z.ideal_regs[t], d)
    } by {
        assert(lane_agrees(x.threads[t], y.threads[t], d));
        assert(lane_agrees(x.threads[t], z.threads[t], d));
        assert(outside_ids(x.ideal_regs[t], y.ideal_regs[t], d));
        assert(outside_ids(x.ideal_regs[t], z.ideal_regs[t], d));
        assert forall|j: u32| !d.contains(j) implies #[trigger] y.ideal_regs[t].get(j)
            == z.ideal_regs[t].get(j) by {
            assert(x.ideal_regs[t].get(j) == y.ideal_regs[t].get(j));
        }
        assert forall|j: int|
            0 <= j < y.threads[t].f.len() && !d.contains(
                j as u32,
            ) implies #[trigger] y.threads[t].f[j] == z.threads[t].f[j] by {
            assert(x.threads[t].f[j] == y.threads[t].f[j]);
        }
    }
}

impl Change {
    pub proof fn early_wait(self, b: Block, z: Sync)
        requires
            self.valid(),
            self.a.scheduled(),
            self.related(z, self.a.j),
        ensures
            ({
                let i = self.a.j;
                let u = self.a.after_wait(z.x, i);
                &&& self.related(z.pair(u, z.y).renewed(), i + 1)
                &&& b.warpgroup(self.a, z.x, u, i)
            }),
    {
        let r = self.a;
        let i = r.j;
        let x = z.x;
        let y = z.y;
        self.poised(z, i);
        self.delayed(z, i);
        let u = r.after_wait(x, i);
        r.wait_step(b, x, u, i);
        r.retain(x);
        assert(r.active(u, i + 1));
        transitive(x, u, y, r.ids());
        z.renew(true, false);
        synchronize(x, i);
        let s = z.pair(u, y).renewed();
        let l = clocks(x)[0][0];
        assert(super::timestamps::visible_reads(x.smem_last_reads, l));
        super::timestamps::record(
            x.smem_last_reads,
            l,
            retired_wgmma_rows(x.pending_wgmmas, 0, r.cutoff(x, i)),
        );
        assert(s.valid());
        assert(self.preserved(s));
    }
}

} // verus!
