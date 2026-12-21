//! Multi-warpgroup (`g >= 1`, `n = 128 * W`) `PendingWgmma` queue projection
//! and retirement framing lemmas, isolated from `WgPlan` for fast SMT.
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use vstd::prelude::*;

verus! {

/// Bundled immutable descriptor for warpgroup collective model lemmas (`<= 6` args).
pub ghost struct WgWgmmaDesc {
    pub l: CoreLaunch,
    pub svc: AsyncService,
    pub c: int,
    pub place: Placement,
    pub lines: Seq<FlatPtxLine>,
    pub g: int,
    pub spc: nat,
    pub d_regs: Seq<RegF32>,
    pub desc_a: Reg64,
    pub desc_b: Reg64,
    pub n_dim: u32,
}

/// Bundled retirement parameters for `lemma_wg_retire_multi`.
pub ghost struct WgRetireCtx {
    pub g: int,
    pub cutoff: nat,
    pub d_id_set: Set<u32>,
    pub row_bound: Set<int>,
}

/// Per-warpgroup projection of `CtaState::pending_wgmmas`.
#[verifier::opaque]
pub open spec fn wg_pending_of(pending: Seq<PendingWgmma>, g: nat) -> Seq<PendingWgmma> {
    pending.filter(|p: PendingWgmma| p.warpgroup == g)
}

/// Pushing one `PendingWgmma` only appends to its own warpgroup's slice.
pub proof fn lemma_wg_pending_push(pending: Seq<PendingWgmma>, pw: PendingWgmma, g: nat)
    ensures
        wg_pending_of(pending.push(pw), g) =~= (if pw.warpgroup == g {
            wg_pending_of(pending, g).push(pw)
        } else {
            wg_pending_of(pending, g)
        }),
{
    reveal(wg_pending_of);
    reveal(Seq::filter);
    let s = pending.push(pw);
    assert(s.drop_last() =~= pending && s.last() == pw);
}

/// Connects `wgmma_latest_pending(pending, g, d_id)` to `wg_pending_of(pending, g as nat)`.
pub proof fn lemma_wg_latest_pending(pending: Seq<PendingWgmma>, g: int, d_id: u32)
    requires
        g >= 0,
        forall|i: int|
            0 <= i < pending.len() && (#[trigger] pending[i]).warpgroup == g as nat
                ==> pending[i].d_reg_ids.contains(d_id),
    ensures
        wg_pending_of(pending, g as nat).len() == 0 ==> wgmma_latest_pending(
            pending,
            g,
            d_id,
        ) is None,
        wg_pending_of(pending, g as nat).len() > 0 ==> wgmma_latest_pending(pending, g, d_id)
            == Some(wg_pending_of(pending, g as nat).last()),
    decreases pending.len(),
{
    reveal(wg_pending_of);
    reveal(Seq::filter);
    if pending.len() > 0 {
        let prev = pending.drop_last();
        let last = pending.last();
        assert(last == pending[pending.len() - 1]);
        assert forall|i: int|
            0 <= i < prev.len() && (#[trigger] prev[i]).warpgroup
                == g as nat implies prev[i].d_reg_ids.contains(d_id) by {
            assert(prev[i] == pending[i]);
        }
        lemma_wg_latest_pending(prev, g, d_id);
        let pred = |p: PendingWgmma| p.warpgroup == g as nat;
        if last.warpgroup == g as nat {
            assert(pred(last) && last.d_reg_ids.contains(d_id));
            assert(pending.filter(pred) == prev.filter(pred).push(last));
        } else {
            assert(!pred(last));
            assert(pending.filter(pred) == prev.filter(pred));
        }
    }
}

/// `WgmmaCommitGroup` for warpgroup `g` seals only `g`'s uncommitted entries and
/// preserves `wg_pending_of(..., g2)` identically for every `g2 != g`.
pub proof fn lemma_wg_pending_commit(pending: Seq<PendingWgmma>, g: int, gid: nat, g2: nat)
    requires
        g >= 0,
    ensures
        ({
            let committed = Seq::new(
                pending.len(),
                |i: int|
                    if pending[i].warpgroup == g as nat && pending[i].group_id is None {
                        PendingWgmma { group_id: Some(gid), ..pending[i] }
                    } else {
                        pending[i]
                    },
            );
            &&& (g2 != g as nat ==> wg_pending_of(committed, g2) =~= wg_pending_of(pending, g2))
            &&& (g2 == g as nat ==> {
                let s0 = wg_pending_of(pending, g2);
                let s1 = wg_pending_of(committed, g2);
                &&& s1.len() == s0.len()
                &&& (forall|k: int|
                    0 <= k < s0.len() ==> #[trigger] s1[k] == (if s0[k].group_id is None {
                        PendingWgmma { group_id: Some(gid), ..s0[k] }
                    } else {
                        s0[k]
                    }))
            })
        }),
    decreases pending.len(),
{
    reveal(wg_pending_of);
    reveal(Seq::filter);
    let committed = Seq::new(
        pending.len(),
        |i: int|
            if pending[i].warpgroup == g as nat && pending[i].group_id is None {
                PendingWgmma { group_id: Some(gid), ..pending[i] }
            } else {
                pending[i]
            },
    );
    if pending.len() > 0 {
        let prev = pending.drop_last();
        let prev_c = Seq::new(
            prev.len(),
            |i: int|
                if prev[i].warpgroup == g as nat && prev[i].group_id is None {
                    PendingWgmma { group_id: Some(gid), ..prev[i] }
                } else {
                    prev[i]
                },
        );
        assert(committed.drop_last() =~= prev_c);
        lemma_wg_pending_commit(prev, g, gid, g2);
    }
}

/// Multi-warpgroup retirement lemma: retiring all entries of warpgroup `rc.g`
/// updates only `[128*g, 128*g+128)` with the last `g`-entry, empties `g`'s queue,
/// preserves all sibling warpgroups' queues and threads, and bounds retired SMEM rows.
pub proof fn lemma_wg_retire_multi(
    rc: WgRetireCtx,
    pending: Seq<PendingWgmma>,
    threads: Seq<ThreadState>,
    ideals: Seq<Map<u32, Cut>>,
)
    requires
        0 <= rc.g && 128 * rc.g + 128 <= threads.len(),
        ideals.len() == threads.len(),
        forall|pi: int|
            0 <= pi < pending.len() && (#[trigger] pending[pi]).warpgroup == rc.g as nat ==> {
                let pw = pending[pi];
                &&& wgmma_is_retired(pw, rc.g, rc.cutoff)
                &&& pw.d_reg_ids == rc.d_id_set
                &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
                &&& (forall|lt: int|
                    0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == rc.d_id_set)
                &&& (forall|lt: int|
                    0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == rc.d_id_set)
                &&& pw.smem_rows.subset_of(rc.row_bound)
            },
    ensures
        ({
            let rt = wgmma_retire_threads(pending, rc.g, rc.cutoff, threads);
            let ri = wgmma_retire_ideals(pending, rc.g, rc.cutoff, ideals);
            let rem = pending.filter(|p: PendingWgmma| !wgmma_is_retired(p, rc.g, rc.cutoff));
            let mine = wg_pending_of(pending, rc.g as nat);
            let leader = 128 * rc.g;
            &&& rt.len() == threads.len() && ri.len() == ideals.len()
            &&& wg_pending_of(rem, rc.g as nat).len() == 0
            &&& (forall|g2: nat|
                g2 != rc.g as nat ==> #[trigger] wg_pending_of(rem, g2) =~= wg_pending_of(
                    pending,
                    g2,
                ))
            &&& (forall|t: int|
                0 <= t < threads.len() && !(leader <= t < leader + 128) ==> #[trigger] rt[t]
                    == threads[t] && ri[t] == ideals[t])
            &&& (forall|lt: int|
                0 <= lt < 128 ==> {
                    let th = #[trigger] rt[leader + lt];
                    let orig = threads[leader + lt];
                    &&& th.pc == orig.pc && th.mem == orig.mem && th.r == orig.r && th.rd == orig.rd
                    &&& th.p == orig.p && th.h == orig.h && th.f.len() == orig.f.len()
                    &&& th.scalar_ordinal == orig.scalar_ordinal
                })
            &&& (mine.len() == 0 ==> rt =~= threads && ri =~= ideals)
            &&& (mine.len() >= 1 ==> (forall|lt: int, id: int|
                0 <= lt < 128 && 0 <= id < threads[leader + lt].f.len() ==> (#[trigger] rt[leader
                    + lt].f[id]) == (if rc.d_id_set.contains(id as u32) {
                    Some(mine.last().result_words[lt][id as u32])
                } else {
                    threads[leader + lt].f[id]
                })) && (forall|lt: int, id: u32|
                0 <= lt < 128 ==> #[trigger] ri[leader + lt].get(id) == (if rc.d_id_set.contains(
                    id,
                ) {
                    Some(mine.last().result_ideals[lt][id])
                } else {
                    ideals[leader + lt].get(id)
                })))
            &&& retired_wgmma_rows(pending, rc.g, rc.cutoff).subset_of(rc.row_bound)
        }),
    decreases pending.len(),
{
    reveal(wg_pending_of);
    reveal(Seq::filter);
    reveal_with_fuel(wgmma_retire_threads, 2);
    reveal_with_fuel(wgmma_retire_ideals, 2);
    reveal_with_fuel(retired_wgmma_rows, 2);
    let rem_pred = |p: PendingWgmma| !wgmma_is_retired(p, rc.g, rc.cutoff);
    if pending.len() == 0 {
        assert forall|g2: nat| g2 != rc.g as nat implies #[trigger] wg_pending_of(
            pending.filter(rem_pred),
            g2,
        ) =~= wg_pending_of(pending, g2) by {
            reveal(wg_pending_of);
            reveal(Seq::filter);
        }
        return;
    }
    let prev = pending.drop_last();
    let last = pending.last();
    assert(last == pending[pending.len() - 1]);
    assert forall|pi: int|
        0 <= pi < prev.len() && (#[trigger] prev[pi]).warpgroup == rc.g as nat implies {
        let pw = prev[pi];
        &&& wgmma_is_retired(pw, rc.g, rc.cutoff)
        &&& pw.d_reg_ids == rc.d_id_set
        &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
        &&& (forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == rc.d_id_set)
        &&& (forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == rc.d_id_set)
        &&& pw.smem_rows.subset_of(rc.row_bound)
    } by {
        assert(prev[pi] == pending[pi]);
    }
    lemma_wg_retire_multi(rc, prev, threads, ideals);
    let leader = 128 * rc.g;
    let prev_rem = prev.filter(rem_pred);
    let rem = pending.filter(rem_pred);
    assert forall|g2: nat| g2 != rc.g as nat implies #[trigger] wg_pending_of(rem, g2)
        =~= wg_pending_of(pending, g2) by {
        reveal(wg_pending_of);
        reveal(Seq::filter);
        if last.warpgroup == rc.g as nat {
            assert(wgmma_is_retired(last, rc.g, rc.cutoff));
            assert(rem == prev_rem);
            assert(wg_pending_of(pending, g2) =~= wg_pending_of(prev, g2));
        } else {
            assert(!wgmma_is_retired(last, rc.g, rc.cutoff));
            assert(rem == prev_rem.push(last));
            lemma_wg_pending_push(prev_rem, last, g2);
            lemma_wg_pending_push(prev, last, g2);
            assert(prev.push(last) =~= pending);
        }
    }
    if last.warpgroup == rc.g as nat {
        assert(wgmma_is_retired(last, rc.g, rc.cutoff));
        assert(rem == prev_rem);
        let rt_prev = wgmma_retire_threads(prev, rc.g, rc.cutoff, threads);
        let ri_prev = wgmma_retire_ideals(prev, rc.g, rc.cutoff, ideals);
        let rt = wgmma_retire_threads(pending, rc.g, rc.cutoff, threads);
        let ri = wgmma_retire_ideals(pending, rc.g, rc.cutoff, ideals);
        assert(wg_pending_of(pending, rc.g as nat) == wg_pending_of(prev, rc.g as nat).push(last));
        assert forall|lt: int, id: int|
            0 <= lt < 128 && 0 <= id < threads[leader + lt].f.len() implies (#[trigger] rt[leader
            + lt].f[id]) == (if rc.d_id_set.contains(id as u32) {
            Some(last.result_words[lt][id as u32])
        } else {
            threads[leader + lt].f[id]
        }) by {
            let _ = rt_prev[leader + lt];
            assert(last.result_words[lt].dom() == rc.d_id_set);
        }
        assert forall|lt: int, id: u32| 0 <= lt < 128 implies #[trigger] ri[leader + lt].get(id)
            == (if rc.d_id_set.contains(id) {
            Some(last.result_ideals[lt][id])
        } else {
            ideals[leader + lt].get(id)
        }) by {
            let _ = ri_prev[leader + lt].get(id);
            assert(last.result_ideals[lt].dom() == rc.d_id_set);
            if rc.d_id_set.contains(id) {
                assert(ri[leader + lt].dom().contains(id) && ri[leader + lt][id]
                    == last.result_ideals[lt][id]);
            } else {
                assert(!last.result_ideals[lt].dom().contains(id));
                assert(ri[leader + lt].get(id) == ri_prev[leader + lt].get(id));
            }
        }
    } else {
        assert(!wgmma_is_retired(last, rc.g, rc.cutoff));
        assert(rem == prev_rem.push(last));
        lemma_wg_pending_push(prev_rem, last, rc.g as nat);
    }
}

/// Preserves thread and ideal vector lengths across `wgmma_retire_*`.
pub proof fn lemma_retire_lens(
    pending: Seq<PendingWgmma>,
    g: int,
    cutoff: nat,
    threads: Seq<ThreadState>,
    ideals: Seq<Map<u32, Cut>>,
)
    ensures
        wgmma_retire_threads(pending, g, cutoff, threads).len() == threads.len(),
        wgmma_retire_ideals(pending, g, cutoff, ideals).len() == ideals.len(),
    decreases pending.len(),
{
    if pending.len() > 0 {
        lemma_retire_lens(pending.drop_last(), g, cutoff, threads, ideals);
    }
}

} // verus!
