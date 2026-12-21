//! Induction at a producer-consumer boundary. At the next backedge the
//! retained group becomes the prefix retired by the following wait.
use super::overlap::*;
use super::simulation::*;
use super::wait_step::*;

verus! {

impl Lane {
    pub open spec fn batch(self, q: Seq<PendingWgmma>, n: nat) -> bool {
        let i = self.t - 128 * self.group;
        let d = self.dst;
        forall|k: int|
            0 <= k < q.len() ==> {
                let p = #[trigger] q[k];
                &&& p.warpgroup == self.group && p.group_id == Some(n)
                &&& p.d_reg_ids.contains(d) ==> {
                    &&& p.result_words.len() == 128 && p.result_ideals.len() == 128
                    &&& p.result_words[i].dom().contains(d)
                    &&& p.result_ideals[i].dom().contains(d)
                }
            }
    }

    pub open spec fn slot(self, x: CtaState) -> bool {
        &&& 0 <= self.group < x.next_wgmma_group.len()
        &&& 128 * self.group <= self.t < 128 * self.group + 128
        &&& self.t < x.threads.len() && self.t < x.ideal_regs.len()
        &&& self.dst < x.threads[self.t].f.len()
    }

    /// Includes the initial empty queue and the steady state with exactly
    /// one committed group. A group may itself have many issued operations.
    pub open spec fn boundary(self, x: CtaState) -> bool {
        &&& self.slot(x)
        &&& self.initialized(x)
        &&& x.pending_wgmmas.len() > 0 ==> x.next_wgmma_group[self.group] > 0
        &&& self.batch(x.pending_wgmmas, self.at(x).cutoff)
    }
}

proof fn clear(c: Consumer, q: Seq<PendingWgmma>)
    requires
        forall|i: int| 0 <= i < q.len() ==> wgmma_is_retired(#[trigger] q[i], c.group, c.cutoff),
    ensures
        c.kept(q).len() == 0,
    decreases q.len(),
{
    reveal(Seq::filter);
    if q.len() > 0 {
        assert(q.last() == q[q.len() - 1]);
        clear(c, q.drop_last());
    }
}

proof fn pending(c: Consumer, p: Seq<PendingWgmma>)
    requires
        p.len() > 0,
        !wgmma_is_retired(p.last(), c.group, c.cutoff),
    ensures
        c.kept(p) == c.kept(p.drop_last()).push(p.last()),
        c.after(p) == c.after(p.drop_last()),
{
    reveal(Seq::filter);
}

proof fn suffix(c: Consumer, old: Seq<PendingWgmma>, new: Seq<PendingWgmma>)
    requires
        forall|i: int|
            0 <= i < old.len() ==> wgmma_is_retired(#[trigger] old[i], c.group, c.cutoff),
        forall|i: int|
            0 <= i < new.len() ==> !wgmma_is_retired(#[trigger] new[i], c.group, c.cutoff),
    ensures
        c.kept(old + new) == new,
        c.after(old + new) == c.after(old),
    decreases new.len(),
{
    hide(Consumer::after);
    hide(Consumer::kept);
    if new.len() == 0 {
        clear(c, old);
        assert(old + new =~= old);
        assert(c.kept(old) =~= new);
    } else {
        let p = old + new;
        assert(p.last() == new[new.len() - 1]);
        assert(p.drop_last() =~= old + new.drop_last());
        assert(!wgmma_is_retired(p.last(), c.group, c.cutoff));
        assert forall|j: int| 0 <= j < new.drop_last().len() implies !wgmma_is_retired(
            #[trigger] new.drop_last()[j],
            c.group,
            c.cutoff,
        ) by {
            assert(new.drop_last()[j] == new[j]);
        }
        suffix(c, old, new.drop_last());
        pending(c, p);
        assert(c.kept(p) == new.drop_last().push(p.last()));
        assert(c.kept(p) =~= new);
    }
}

/// No scalar may read or overwrite a retained destination. Registers
/// supplying an RS operand remain protected against writes as well.
pub proof fn conflict(a: Lane, x: CtaState, op: KernelInst, i: int, d: u32)
    requires
        a.boundary(x),
        0 <= i < x.pending_wgmmas.len(),
        (x.pending_wgmmas[i].d_reg_ids.contains(d) && inst_touches_f(op, d)) || (
        x.pending_wgmmas[i].a_reg_ids.contains(d) && inst_writes_r(op, d)),
    ensures
        !wgmma_reg_hazard_free(x.pending_wgmmas, a.t, op),
{
    assert(a.t / 128 == a.group);
    assert(x.pending_wgmmas[i].warpgroup == a.group);
}

/// One iteration appends a nonempty group. Its predecessor is retired
/// exactly once. An arbitrary independent scalar instruction is now safe
/// with respect to all pending WGMMA destinations and sources.
#[verifier::rlimit(16)]
pub proof fn rotate(a: Lane, before: CtaState, w: Wait, new: Seq<PendingWgmma>, op: KernelInst)
    requires
        a.boundary(before),
        w.executed(a.group),
        a.slot(w.pre),
        a.initialized(w.pre),
        w.pre.pending_wgmmas == before.pending_wgmmas + new,
        w.pre.next_wgmma_group[a.group] == before.next_wgmma_group[a.group] + 1,
        a.batch(new, before.next_wgmma_group[a.group]),
        new.len() > 0,
        forall|i: int|
            #![trigger new[i]]
            0 <= i < new.len() ==> {
                &&& forall|d: u32| #[trigger]
                    new[i].d_reg_ids.contains(d) ==> !inst_touches_f(op, d)
                &&& forall|d: u32| #[trigger] new[i].a_reg_ids.contains(d) ==> !inst_writes_r(op, d)
            },
    ensures
        a.boundary(w.post),
        w.post.next_wgmma_group[a.group] == before.next_wgmma_group[a.group] + 1,
        w.post.pending_wgmmas == new,
        w.post.threads[a.t].f == a.at(w.pre).after(before.pending_wgmmas).threads[a.t].f,
        w.post.ideal_regs == a.at(w.pre).after(before.pending_wgmmas).ideals,
        a.operand(w.post) == a.operand(w.pre) && a.operand(w.post).0,
        wgmma_reg_hazard_free(w.post.pending_wgmmas, a.t, op),
{
    hide(Consumer::after);
    hide(Consumer::kept);
    hide(Consumer::source);
    hide(Lane::operand);
    hide(wgmma_reg_hazard_free);
    let c = a.at(w.pre);
    let prev = before.pending_wgmmas;
    let q = w.pre.pending_wgmmas;
    let n = before.next_wgmma_group[a.group];
    assert(c.cutoff == n);
    assert forall|i: int| 0 <= i < prev.len() implies wgmma_is_retired(
        #[trigger] prev[i],
        a.group,
        n,
    ) by {
        assert(prev[i].group_id == Some(a.at(before).cutoff));
    }
    assert forall|i: int| 0 <= i < new.len() implies !wgmma_is_retired(
        #[trigger] new[i],
        a.group,
        n,
    ) by {
        assert(new[i].group_id == Some(n));
    }
    suffix(c, prev, new);
    assert forall|i: int| 0 <= i < q.len() implies {
        let p = #[trigger] q[i];
        &&& p.warpgroup == a.group && p.group_id is Some && p.group_id->Some_0 <= n
        &&& wgmma_is_retired(p, a.group, n) == (i < prev.len())
        &&& p.d_reg_ids.contains(a.dst) ==> {
            &&& p.result_words.len() == 128 && p.result_ideals.len() == 128
            &&& p.result_words[a.t - 128 * a.group].dom().contains(a.dst)
            &&& p.result_ideals[a.t - 128 * a.group].dom().contains(a.dst)
        }
        &&& p.group_id == Some(n) ==> {
            &&& forall|id: u32| #[trigger] p.d_reg_ids.contains(id) ==> !inst_touches_f(op, id)
            &&& forall|id: u32| #[trigger] p.a_reg_ids.contains(id) ==> !inst_writes_r(op, id)
        }
    } by {
        if i < prev.len() {
            assert(q[i] == prev[i]);
        } else {
            assert(q[i] == new[i - prev.len()]);
        }
    }
    assert(c.valid(q));
    wait_one(c, q, n + 1, op);
    w.project(a);
    assert(a.slot(w.post));
}

} // verus!
