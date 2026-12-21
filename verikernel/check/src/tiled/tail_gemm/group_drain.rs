//! Join two retirement histories. At a full drain the last pending result
//! supplies every destination word and ideal value in both executions.
use super::group_frame::*;
use super::group_retire::*;
use super::group_state::*;
use super::inflight::*;
use super::retention::*;
use super::simulation::*;
use super::timestamps::*;

verus! {

impl Ring {
    pub open spec fn drained(self, x: CtaState) -> CtaState {
        self.after_wait(x, self.k)
    }

    pub proof fn finish(self, b: Block, x: CtaState)
        requires
            self.valid(),
            self.active(x, self.k),
            poised(x, self.k),
            cta_state_shapes(x, 128),
        ensures
            ({
                let y = self.drained(x);
                let q = x.pending_wgmmas;
                &&& cta_state_shapes(y, 128) && poised(y, self.k + 1) && self.outside(y)
                &&& y.pending_wgmmas.len() == 0
                &&& q.len() > 0 && q.last().d_reg_ids == self.ids()
                &&& registers_agree(x, y, self.ids()) && written(y, q.last())
                &&& y.vclock == clocks(x)
            }),
    {
        let n = x.next_wgmma_group[0];
        let i = self.k;
        let q = x.pending_wgmmas;
        let v = writeback(x, q, n);
        let y = self.drained(x);
        self.release_all(x);
        self.wait_step(b, x, y, i);
        let p = q.last();
        assert(y.ideal_regs == v.ideal_regs);
        assert forall|t: int| 0 <= t < 128 implies {
            let f = (#[trigger] y.threads[t]).f;
            &&& forall|d: int|
                0 <= d < f.len() && p.d_reg_ids.contains(d as u32) ==> #[trigger] f[d] == Some(
                    p.result_words[t][d as u32],
                )
            &&& forall|d: u32|
                p.d_reg_ids.contains(d) ==> #[trigger] y.ideal_regs[t].get(d) == Some(
                    p.result_ideals[t][d],
                )
        } by {
            assert(y.threads[t].f == v.threads[t].f);
        }
    }
}

pub proof fn agree(x: CtaState, y: CtaState, p: PendingWgmma, q: PendingWgmma)
    requires
        registers_agree(x, y, p.d_reg_ids),
        p.d_reg_ids == q.d_reg_ids,
        written(x, p),
        written(y, q),
        p.result_words == q.result_words,
        p.result_ideals == q.result_ideals,
    ensures
        registers_agree(x, y, Set::empty()),
{
    let ids = p.d_reg_ids;
    assert forall|t: int| 0 <= t < 128 implies {
        &&& lane_agrees(#[trigger] x.threads[t], y.threads[t], Set::empty())
        &&& outside_ids(x.ideal_regs[t], y.ideal_regs[t], Set::empty())
    } by {
        assert(lane_agrees(x.threads[t], y.threads[t], ids));
        assert(outside_ids(x.ideal_regs[t], y.ideal_regs[t], ids));
        assert forall|j: int| 0 <= j < x.threads[t].f.len() implies #[trigger] x.threads[t].f[j]
            == y.threads[t].f[j] by {
            if ids.contains(j as u32) {
                assert(x.threads[t].f[j] == Some(p.result_words[t][j as u32]));
                assert(y.threads[t].f[j] == Some(q.result_words[t][j as u32]));
            }
        }
        assert forall|j: u32| #[trigger] x.ideal_regs[t].get(j) == y.ideal_regs[t].get(j) by {
            if ids.contains(j) {
                assert(x.ideal_regs[t].get(j) == Some(p.result_ideals[t][j]));
                assert(y.ideal_regs[t].get(j) == Some(q.result_ideals[t][j]));
            }
        }
    }
}

impl Change {
    pub proof fn drain(self, b: Block, z: Sync)
        requires
            self.valid(),
            self.synced(z, self.a.k),
        ensures
            self.exterior(z.pair(self.a.drained(z.x), self.b.drained(z.y)).renewed()),
    {
        let x = z.x;
        let y = z.y;
        self.constants();
        self.a.finish(b, x);
        self.b.finish(b, y);
        let u = self.a.drained(x);
        let v = self.b.drained(y);
        let d = self.a.ids();
        transitive(x, y, u, d);
        transitive(y, u, v, d);
        agree(u, v, x.pending_wgmmas.last(), y.pending_wgmmas.last());
        complete(u, v, self.a.k + 1);
        z.renew(true, true);
        synchronize(x, self.a.k);
        synchronize(y, self.b.k);
        let a = clocks(x)[0][0];
        let c = clocks(y)[0][0];
        assert(visible_reads(x.smem_last_reads, a));
        assert(visible_reads(y.smem_last_reads, c));
        record(
            x.smem_last_reads,
            a,
            retired_wgmma_rows(x.pending_wgmmas, 0, x.next_wgmma_group[0]),
        );
        record(
            y.smem_last_reads,
            c,
            retired_wgmma_rows(y.pending_wgmmas, 0, y.next_wgmma_group[0]),
        );
        let s = z.pair(u, v).renewed();
        assert(s.valid());
        assert(u.pending_wgmmas =~= v.pending_wgmmas);
        assert(self.preserved(s));
    }
}

} // verus!
