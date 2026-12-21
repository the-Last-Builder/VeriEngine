//! Physical and ideal accumulator forwarding across a warpgroup wait.
//! Each iteration can append a newly committed group to the retained suffix.
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use vstd::prelude::*;

verus! {

pub ghost struct Consumer {
    pub group: int,
    pub thread: int,
    pub reg: u32,
    pub cutoff: nat,
    pub threads: Seq<ThreadState>,
    pub ideals: Seq<Map<u32, Cut>>,
}

impl Consumer {
    pub open spec fn valid(self, q: Seq<PendingWgmma>) -> bool {
        let t = self.thread;
        let g = self.group;
        let d = self.reg;
        &&& 0 <= g && 128 * g <= t < 128 * g + 128
        &&& t < self.threads.len() && t < self.ideals.len()
        &&& d < self.threads[t].f.len()
        &&& forall|i: int|
            0 <= i < q.len() && (#[trigger] q[i]).warpgroup == g && q[i].d_reg_ids.contains(d) ==> {
                let a = q[i];
                &&& a.result_words.len() == 128 && a.result_ideals.len() == 128
                &&& a.result_words[t - 128 * g].dom().contains(d)
                &&& a.result_ideals[t - 128 * g].dom().contains(d)
            }
        &&& forall|i: int, j: int|
            0 <= i < j < q.len() && (#[trigger] q[i]).warpgroup == g && wgmma_is_retired(
                #[trigger] q[j],
                g,
                self.cutoff,
            ) ==> wgmma_is_retired(q[i], g, self.cutoff)
    }

    pub open spec fn kept(self, q: Seq<PendingWgmma>) -> Seq<PendingWgmma> {
        q.filter(|p: PendingWgmma| !wgmma_is_retired(p, self.group, self.cutoff))
    }

    pub open spec fn after(self, q: Seq<PendingWgmma>) -> Self {
        Consumer {
            threads: wgmma_retire_threads(q, self.group, self.cutoff, self.threads),
            ideals: wgmma_retire_ideals(q, self.group, self.cutoff, self.ideals),
            ..self
        }
    }

    /// The source selected by the next same-shape, accumulating MMA.
    pub open spec fn source(self, q: Seq<PendingWgmma>) -> (Option<int>, Option<Cut>) {
        let d = self.reg;
        let i = self.thread - 128 * self.group;
        match wgmma_latest_pending(q, self.group, d) {
            Some(p) => (p.result_words[i].get(d), p.result_ideals[i].get(d)),
            None => (self.threads[self.thread].f[d as int], self.ideals[self.thread].get(d)),
        }
    }
}

proof fn no_forwarding(c: Consumer, q: Seq<PendingWgmma>)
    requires
        c.group >= 0,
        forall|i: int|
            0 <= i < q.len() && (#[trigger] q[i]).warpgroup == c.group ==> wgmma_is_retired(
                q[i],
                c.group,
                c.cutoff,
            ),
    ensures
        wgmma_latest_pending(c.kept(q), c.group, c.reg) is None,
    decreases q.len(),
{
    if q.len() > 0 {
        let pre = q.drop_last();
        no_forwarding(c, pre);
        let p = q.last();
        assert(p == q[q.len() - 1]);
        reveal(Seq::filter);
        if !wgmma_is_retired(p, c.group, c.cutoff) {
            assert(c.kept(q) == c.kept(pre).push(p));
            assert(c.kept(q).drop_last() =~= c.kept(pre));
            assert(c.kept(q).last() == p);
            assert(p.warpgroup != c.group as nat);
        } else {
            assert(c.kept(q) == c.kept(pre));
        }
    } else {
        reveal(Seq::filter);
    }
}

/// Retiring any committed prefix preserves both projections, even when
/// successive issues target the same destination and only the newest wins.
pub proof fn retire_prefix(c: Consumer, q: Seq<PendingWgmma>)
    requires
        c.valid(q),
    ensures
        c.after(q).source(c.kept(q)) == c.source(q),
        c.after(q).threads.len() == c.threads.len(),
        c.after(q).ideals.len() == c.ideals.len(),
        c.after(q).threads[c.thread].f.len() == c.threads[c.thread].f.len(),
    decreases q.len(),
{
    let g = c.group;
    let d = c.reg;
    let t = c.thread;
    if q.len() == 0 {
        reveal(Seq::filter);
        assert(c.kept(q) =~= q);
        return;
    }
    let pre = q.drop_last();
    let p = q.last();
    assert(p == q[q.len() - 1]);
    retire_prefix(c, pre);
    let old = c.after(pre);
    let new = c.after(q);
    reveal(Seq::filter);
    if wgmma_is_retired(p, g, c.cutoff) {
        no_forwarding(c, q);
        assert(c.kept(q) == c.kept(pre));
        assert(new.threads[t] == apply_one_wgmma_thread(
            old.threads[t],
            p.result_words[t - 128 * g],
            p.d_reg_ids,
        ));
        assert(new.ideals[t] == apply_one_wgmma_ideals(
            old.ideals[t],
            p.result_ideals[t - 128 * g],
            p.d_reg_ids,
        ));
        if p.d_reg_ids.contains(d) {
            assert(p.result_ideals[t - 128 * g].dom().contains(d));
            assert(new.ideals[t].dom().contains(d));
        } else {
            assert(new.ideals[t].get(d) == old.ideals[t].get(d));
        }
    } else {
        assert(c.kept(q) == c.kept(pre).push(p));
        assert(c.kept(q).drop_last() =~= c.kept(pre));
        assert(c.kept(q).last() == p);
        assert(new == old);
    }
}

/// The exact cutoff used by the CTA transition for WgmmaWaitGroup(1).
/// Other warpgroups keep every entry. A scalar consumer must avoid all
/// retained destinations and must preserve the RS source registers.
pub proof fn wait_one(c: Consumer, q: Seq<PendingWgmma>, next: nat, op: KernelInst)
    requires
        c.valid(q),
        next >= 1,
        c.cutoff == next - 1,
        forall|i: int|
            0 <= i < q.len() && (#[trigger] q[i]).warpgroup == c.group ==> q[i].group_id is Some
                && q[i].group_id->Some_0 < next,
        forall|i: int|
            0 <= i < q.len() && (#[trigger] q[i]).warpgroup == c.group && q[i].group_id == Some(
                c.cutoff,
            ) ==> {
                &&& forall|id: u32| #[trigger]
                    q[i].d_reg_ids.contains(id) ==> !inst_touches_f(op, id)
                &&& forall|id: u32| #[trigger]
                    q[i].a_reg_ids.contains(id) ==> !inst_writes_r(op, id)
            },
    ensures
        c.after(q).source(c.kept(q)) == c.source(q),
        c.kept(q) == q.filter(
            |p: PendingWgmma| p.warpgroup != c.group || p.group_id == Some(c.cutoff),
        ),
        wgmma_reg_hazard_free(c.kept(q), c.thread, op),
{
    retire_prefix(c, q);
    isolate(c, q, op);
}

proof fn isolate(c: Consumer, q: Seq<PendingWgmma>, op: KernelInst)
    requires
        0 <= c.group,
        128 * c.group <= c.thread < 128 * c.group + 128,
        forall|i: int|
            0 <= i < q.len() && (#[trigger] q[i]).warpgroup == c.group ==> q[i].group_id is Some
                && q[i].group_id->Some_0 <= c.cutoff,
        forall|i: int|
            0 <= i < q.len() && (#[trigger] q[i]).warpgroup == c.group && q[i].group_id == Some(
                c.cutoff,
            ) ==> {
                &&& forall|id: u32| #[trigger]
                    q[i].d_reg_ids.contains(id) ==> !inst_touches_f(op, id)
                &&& forall|id: u32| #[trigger]
                    q[i].a_reg_ids.contains(id) ==> !inst_writes_r(op, id)
            },
    ensures
        c.kept(q) == q.filter(
            |p: PendingWgmma| p.warpgroup != c.group || p.group_id == Some(c.cutoff),
        ),
        wgmma_reg_hazard_free(c.kept(q), c.thread, op),
    decreases q.len(),
{
    reveal(Seq::filter);
    assert(c.thread / 128 == c.group);
    if q.len() > 0 {
        let pre = q.drop_last();
        isolate(c, pre, op);
        let p = q.last();
        assert(p == q[q.len() - 1]);
        if !wgmma_is_retired(p, c.group, c.cutoff) {
            assert(c.kept(q) == c.kept(pre).push(p));
            assert forall|i: int|
                0 <= i < c.kept(q).len() && (#[trigger] c.kept(q)[i]).warpgroup == c.group implies {
                &&& forall|id: u32| #[trigger]
                    c.kept(q)[i].d_reg_ids.contains(id) ==> !inst_touches_f(op, id)
                &&& forall|id: u32| #[trigger]
                    c.kept(q)[i].a_reg_ids.contains(id) ==> !inst_writes_r(op, id)
            } by {
                if i < c.kept(pre).len() {
                    assert(c.kept(q)[i] == c.kept(pre)[i]);
                } else {
                    assert(c.kept(q)[i] == p);
                }
            }
        }
    }
}

} // verus!
