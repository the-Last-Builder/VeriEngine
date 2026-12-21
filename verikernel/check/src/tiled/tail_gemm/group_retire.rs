//! Commit order determines the last physical write. Every accumulated
//! destination is present in the last record, including its ideal value.
use super::group_state::*;
use super::inflight::*;
use super::simulation::*;

verus! {

pub open spec fn writeback(x: CtaState, q: Seq<PendingWgmma>, n: nat) -> CtaState {
    CtaState {
        threads: wgmma_retire_threads(q, 0, n, x.threads),
        ideal_regs: wgmma_retire_ideals(q, 0, n, x.ideal_regs),
        ..x
    }
}

pub open spec fn written(y: CtaState, p: PendingWgmma) -> bool {
    forall|t: int|
        0 <= t < 128 ==> {
            let f = (#[trigger] y.threads[t]).f;
            &&& forall|d: int|
                0 <= d < f.len() && p.d_reg_ids.contains(d as u32) ==> #[trigger] f[d] == Some(
                    p.result_words[t][d as u32],
                )
            &&& forall|d: u32|
                p.d_reg_ids.contains(d) ==> #[trigger] y.ideal_regs[t].get(d) == Some(
                    p.result_ideals[t][d],
                )
        }
}

impl Ring {
    /// Every write stays in the accumulator. Later records win in both
    /// register files, regardless of when an earlier prefix was retired.
    pub proof fn impact(self, x: CtaState, q: Seq<PendingWgmma>, n: nat)
        requires
            cta_state_shapes(x, 128),
            forall|i: int| 0 <= i < q.len() ==> self.item(#[trigger] q[i], x.next_wgmma_group[0]),
        ensures
            cta_state_shapes(writeback(x, q, n), 128),
            registers_agree(x, writeback(x, q, n), self.ids()),
            q.len() > 0 && wgmma_is_retired(q.last(), 0, n) ==> written(
                writeback(x, q, n),
                q.last(),
            ),
        decreases q.len(),
    {
        let y = writeback(x, q, n);
        let ids = self.ids();
        if q.len() == 0 {
            assert(y == x);
            return;
        }
        let p = q.last();
        assert(q[q.len() - 1] == p);
        assert(self.item(p, x.next_wgmma_group[0]));
        let a = q.drop_last();
        assert forall|i: int| 0 <= i < a.len() implies self.item(
            #[trigger] a[i],
            x.next_wgmma_group[0],
        ) by {
            assert(a[i] == q[i]);
        }
        self.impact(x, a, n);
        let v = writeback(x, a, n);
        if !wgmma_is_retired(p, 0, n) {
            assert(v == y);
            return;
        }
        assert forall|t: int| 0 <= t < 128 implies {
            &&& lane_agrees(#[trigger] x.threads[t], y.threads[t], ids)
            &&& outside_ids(x.ideal_regs[t], y.ideal_regs[t], ids)
        } by {
            assert(lane_agrees(x.threads[t], v.threads[t], ids));
            assert(outside_ids(x.ideal_regs[t], v.ideal_regs[t], ids));
            assert(y.threads[t] == apply_one_wgmma_thread(v.threads[t], p.result_words[t], ids));
            assert(y.ideal_regs[t] == apply_one_wgmma_ideals(
                v.ideal_regs[t],
                p.result_ideals[t],
                ids,
            ));
            assert forall|j: u32| !ids.contains(j) implies #[trigger] x.ideal_regs[t].get(j)
                == y.ideal_regs[t].get(j) by {
                assert(x.ideal_regs[t].get(j) == v.ideal_regs[t].get(j));
            }
        }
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
            assert(p.result_words[t].dom() == ids && p.result_ideals[t].dom() == ids);
            assert(y.threads[t] == apply_one_wgmma_thread(v.threads[t], p.result_words[t], ids));
            assert(y.ideal_regs[t] == apply_one_wgmma_ideals(
                v.ideal_regs[t],
                p.result_ideals[t],
                ids,
            ));
        }
    }

    pub proof fn release_all(self, x: CtaState)
        requires
            self.valid(),
            self.active(x, self.k),
            cta_state_shapes(x, 128),
        ensures
            ({
                let q = x.pending_wgmmas;
                let n = x.next_wgmma_group[0];
                let v = writeback(x, q, n);
                &&& registers_agree(x, v, self.ids()) && cta_state_shapes(v, 128)
                &&& q.len() > 0 && q.last().d_reg_ids == self.ids() && written(v, q.last())
                &&& q.filter(|p: PendingWgmma| !wgmma_is_retired(p, 0, n)).len() == 0
            }),
    {
        let q = x.pending_wgmmas;
        let n = x.next_wgmma_group[0];
        self.impact(x, q, n);
        assert(q.last() == q[q.len() - 1]);
        assert(self.item(q.last(), n));
        assert forall|k: int| 0 <= k < q.len() implies wgmma_is_retired(#[trigger] q[k], 0, n) by {
            assert(self.item(q[k], n));
        }
        clear(q, n);
    }
}

proof fn clear(q: Seq<PendingWgmma>, n: nat)
    requires
        forall|i: int| 0 <= i < q.len() ==> wgmma_is_retired(#[trigger] q[i], 0, n),
    ensures
        q.filter(|p: PendingWgmma| !wgmma_is_retired(p, 0, n)).len() == 0,
    decreases q.len(),
{
    reveal(Seq::filter);
    if q.len() > 0 {
        assert(q.last() == q[q.len() - 1]);
        clear(q.drop_last(), n);
    }
}

pub open spec fn waited(x: CtaState, i: nat, n: nat) -> CtaState {
    let q = x.pending_wgmmas;
    let u = writeback(x, q, n);
    CtaState {
        threads: registers(u, i),
        ideal_regs: u.ideal_regs,
        pending_wgmmas: q.filter(|p: PendingWgmma| !wgmma_is_retired(p, 0, n)),
        smem_last_reads: record_smem_reads_rows(
            x.smem_last_reads,
            retired_wgmma_rows(q, 0, n),
            0,
            clocks(x)[0][0],
        ),
        ..advance_all(x, i)
    }
}

} // verus!
