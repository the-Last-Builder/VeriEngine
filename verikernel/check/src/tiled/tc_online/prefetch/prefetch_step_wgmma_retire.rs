//! Publish the last of four committed results to the architectural register file.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_step_wgmma_input::*;
use super::prefetch_step_wgmma_model::*;
use super::prefetch_step_wgmma_sync::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

impl PfWg {
    pub(super) open spec fn retired(self, rs: PfRingState) -> PrefetchGhost {
        let na = self.plan.acc_regs().len();
        let regs = self.plan.acc_regs();
        let pw = self.pre.pending_wgmmas.last();
        PrefetchGhost {
            ring: rs,
            acc_steps: Seq::new(na, |ai: int| 4 * (self.g.ring.cons_k + 1)),
            acc_words: Seq::new(
                128,
                |t: int| Seq::new(na, |ai: int| pw.result_words[t][regs[ai].id]),
            ),
            acc_ideals: Seq::new(
                128,
                |t: int| Seq::new(na, |ai: int| pw.result_ideals[t][regs[ai].id]),
            ),
            ..self.g
        }
    }

    pub(super) open spec fn wait_frame(self, post: CtaState) -> bool {
        let pre = self.pre;
        let regs = self.plan.acc_regs();
        let pw = pre.pending_wgmmas.last();
        let rc = self.se.rc;
        let si = self.g.ring.cons_k % (rc.lay.stages as nat);
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
        &&& post.pending_wgmmas.len() == 0
        &&& (forall|r: int| #[trigger]
            self.rows().contains(r) ==> (sa <= r && r + 16 <= sa + rc.lay.a_bytes) || (sb <= r && r
                + 16 <= sb + rc.lay.b_bytes))
        &&& (forall|t: int|
            0 <= t < 128 ==> {
                let th = #[trigger] post.threads[t];
                &&& th.pc == self.pc() + 1
                &&& th.r == pre.threads[t].r && th.rd == pre.threads[t].rd && th.p
                    == pre.threads[t].p
                &&& th.f.len() == pre.threads[t].f.len() && th.mem == pre.threads[t].mem
            })
        &&& (forall|lt: int, ai: int|
            0 <= lt < 128 && 0 <= ai < regs.len() ==> {
                let rid = (#[trigger] regs[ai]).id;
                let w = pw.result_words[lt][rid];
                let id = pw.result_ideals[lt][rid];
                &&& pf_acc_val_ok(rc, &self.plan, 4 * (self.g.ring.cons_k + 1), lt, ai, w, id)
                &&& (#[trigger] post.threads[lt]).f[rid as int] == Some(w)
                &&& post.ideal_regs[lt].get(rid) == Some(id)
            })
    }
}

pub(super) proof fn lemma_wait_frame(x: PfWg)
    requires
        x.input(),
        x.wait(),
    ensures
        x.wait_frame(x.sync_post()),
{
    lemma_four_issued(x);
    let pre = x.pre;
    let post = x.sync_post();
    let pending = pre.pending_wgmmas;
    let last = pending.last();
    let cutoff = pre.next_wgmma_group[0];
    let regs = x.plan.acc_regs();
    let rc = x.se.rc;
    let si = x.g.ring.cons_k % (rc.lay.stages as nat);
    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
    let ids = regf32_seq_set(regs);
    reveal(pf_acc_wgmma_inv);
    assert(last == pending[3]);
    assert forall|pi: int| 0 <= pi < pending.len() implies wgmma_is_retired(
        #[trigger] pending[pi],
        0,
        cutoff,
    ) by {
        assert(pending[pi].group_id == Some((cutoff - 1) as nat));
    }
    lemma_pending_filter_empty(pending, |pw: PendingWgmma| !wgmma_is_retired(pw, 0, cutoff));
    lemma_wgmma_retire_all_facts(
        pending,
        cutoff,
        ids,
        sa,
        rc.lay.a_bytes as int,
        sb,
        rc.lay.b_bytes as int,
        pre.threads,
        pre.ideal_regs,
    );
    let rt = wgmma_retire_threads(pending, 0, cutoff, pre.threads);
    let ri = wgmma_retire_ideals(pending, 0, cutoff, pre.ideal_regs);
    assert forall|lt: int, ai: int| 0 <= lt < 128 && 0 <= ai < regs.len() implies {
        let rid = (#[trigger] regs[ai]).id;
        let w = last.result_words[lt][rid];
        let id = last.result_ideals[lt][rid];
        &&& pf_acc_val_ok(rc, &x.plan, 4 * (x.g.ring.cons_k + 1), lt, ai, w, id)
        &&& (#[trigger] post.threads[lt]).f[rid as int] == Some(w)
        &&& post.ideal_regs[lt].get(rid) == Some(id)
    } by {
        let rid = regs[ai].id;
        lemma_regf32_seq_set_contains(regs, ai);
        assert(rid < pre.threads[lt].f.len()) by {
            reveal(pf_acc_regs_inv);
            assert(x.g.acc_words[lt].len() == regs.len());
            assert(x.g.acc_steps[ai] == 4 * x.g.ring.cons_k);
            assert(spec_current_f(pre.threads[lt], regs[ai]) is Ok);
        }
        assert(rt[lt].f[rid as int] == Some(last.result_words[lt][rid]));
        assert(ri[lt].get(rid) == Some(last.result_ideals[lt][rid]));
    }
}

} // verus!
