//! Pure `Seq<PendingWgmma>` filter lemmas (`wg_pending`, `wgmma_latest_pending`)
//! supporting Hopper (`TcBackend::Wgmma`) warpgroup collective proofs.
use super::cta_wgmma_spec::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Pushing one `PendingWgmma` updates `wg_pending(..., wg)` iff `pw.warpgroup == wg`.
pub proof fn lemma_wg_pending_push(pending: Seq<PendingWgmma>, pw: PendingWgmma, wg: nat)
    ensures
        wg_pending(pending.push(pw), wg) =~= (if pw.warpgroup == wg {
            wg_pending(pending, wg).push(pw)
        } else {
            wg_pending(pending, wg)
        }),
{
    reveal(Seq::filter);
    assert(pending.push(pw).drop_last() =~= pending && pending.push(pw).last() == pw);
}

/// Committing uncommitted entries of `wg` preserves `wg_pending(..., wg2)` for `wg2 != wg`
/// and maps `group_id = Some(gid)` pointwise on `wg_pending(..., wg)`.
pub proof fn lemma_wg_pending_commit(pending: Seq<PendingWgmma>, wg: nat, gid: nat, wg2: nat)
    ensures
        ({
            let committed = Seq::new(
                pending.len(),
                |i: int|
                    if pending[i].warpgroup == wg && pending[i].group_id is None {
                        PendingWgmma { group_id: Some(gid), ..pending[i] }
                    } else {
                        pending[i]
                    },
            );
            &&& (wg2 != wg ==> wg_pending(committed, wg2) =~= wg_pending(pending, wg2))
            &&& (wg2 == wg ==> {
                let w1 = wg_pending(pending, wg);
                let w2 = wg_pending(committed, wg);
                &&& w2.len() == w1.len()
                &&& forall|k: int|
                    0 <= k < w1.len() ==> (#[trigger] w2[k]) == (if w1[k].group_id is None {
                        PendingWgmma { group_id: Some(gid), ..w1[k] }
                    } else {
                        w1[k]
                    })
            })
        }),
    decreases pending.len(),
{
    reveal(Seq::filter);
    let committed = Seq::new(
        pending.len(),
        |i: int|
            if pending[i].warpgroup == wg && pending[i].group_id is None {
                PendingWgmma { group_id: Some(gid), ..pending[i] }
            } else {
                pending[i]
            },
    );
    if pending.len() > 0 {
        let p_prev = pending.drop_last();
        lemma_wg_pending_commit(p_prev, wg, gid, wg2);
        let c_prev = Seq::new(
            p_prev.len(),
            |i: int|
                if p_prev[i].warpgroup == wg && p_prev[i].group_id is None {
                    PendingWgmma { group_id: Some(gid), ..p_prev[i] }
                } else {
                    p_prev[i]
                },
        );
        assert(committed.drop_last() =~= c_prev);
        let last = pending.last();
        let clast = committed.last();
        if wg2 != wg {
            assert((clast.warpgroup == wg2) == (last.warpgroup == wg2));
            if last.warpgroup == wg2 {
                assert(clast == last);
            }
        } else if last.warpgroup == wg {
            assert(wg_pending(pending, wg) =~= wg_pending(p_prev, wg).push(last));
            assert(wg_pending(committed, wg) =~= wg_pending(c_prev, wg).push(clast));
        }
    }
}

/// Retiring `wg` leaves `wg_pending(..., wg2)` untouched for `wg2 != wg` and empties
/// `wg_pending(..., wg)` when all `wg` entries satisfy `wgmma_is_retired`.
pub proof fn lemma_wg_pending_retire(pending: Seq<PendingWgmma>, wg: nat, cutoff: nat, wg2: nat)
    ensures
        ({
            let rem = pending.filter(|p: PendingWgmma| !wgmma_is_retired(p, wg as int, cutoff));
            &&& (wg2 != wg ==> wg_pending(rem, wg2) =~= wg_pending(pending, wg2))
            &&& (wg2 == wg && (forall|k: int|
                0 <= k < wg_pending(pending, wg).len() ==> wgmma_is_retired(
                    #[trigger] wg_pending(pending, wg)[k],
                    wg as int,
                    cutoff,
                )) ==> wg_pending(rem, wg) =~= Seq::<PendingWgmma>::empty())
        }),
    decreases pending.len(),
{
    reveal(Seq::filter);
    let rem = pending.filter(|p: PendingWgmma| !wgmma_is_retired(p, wg as int, cutoff));
    if pending.len() > 0 {
        let prev = pending.drop_last();
        let last = pending.last();
        let rem_prev = prev.filter(|p: PendingWgmma| !wgmma_is_retired(p, wg as int, cutoff));
        if forall|j: int|
            0 <= j < wg_pending(pending, wg).len() ==> wgmma_is_retired(
                #[trigger] wg_pending(pending, wg)[j],
                wg as int,
                cutoff,
            ) {
            assert forall|k: int| 0 <= k < wg_pending(prev, wg).len() implies wgmma_is_retired(
                #[trigger] wg_pending(prev, wg)[k],
                wg as int,
                cutoff,
            ) by {
                assert(wg_pending(pending, wg)[k] == wg_pending(prev, wg)[k]);
            }
        }
        lemma_wg_pending_retire(prev, wg, cutoff, wg2);
        if !wgmma_is_retired(last, wg as int, cutoff) {
            assert(rem =~= rem_prev.push(last) && rem.drop_last() =~= rem_prev);
            if wg2 == wg && last.warpgroup == wg && (forall|k: int|
                0 <= k < wg_pending(pending, wg).len() ==> wgmma_is_retired(
                    #[trigger] wg_pending(pending, wg)[k],
                    wg as int,
                    cutoff,
                )) {
                assert(wg_pending(pending, wg).last() == last);
            }
        } else {
            assert(rem =~= rem_prev && last.warpgroup == wg);
        }
    }
}

/// `wgmma_latest_pending(pending, wg, d_id)` depends solely on `wg_pending(pending, wg)`.
pub proof fn lemma_wg_latest_pending(pending: Seq<PendingWgmma>, wg: int, d_id: u32)
    requires
        wg >= 0,
    ensures
        wg_pending(pending, wg as nat).len() == 0 ==> wgmma_latest_pending(
            pending,
            wg,
            d_id,
        ) is None,
        wg_pending(pending, wg as nat).len() > 0 && wg_pending(
            pending,
            wg as nat,
        ).last().d_reg_ids.contains(d_id) ==> wgmma_latest_pending(pending, wg, d_id) == Some(
            wg_pending(pending, wg as nat).last(),
        ),
    decreases pending.len(),
{
    reveal(Seq::filter);
    if pending.len() > 0 {
        let prev = pending.drop_last();
        let last = pending.last();
        lemma_wg_latest_pending(prev, wg, d_id);
        if last.warpgroup == wg as nat {
            assert(wg_pending(pending, wg as nat) =~= wg_pending(prev, wg as nat).push(last));
            assert(wg_pending(pending, wg as nat).last() == last);
        } else {
            assert(wg_pending(pending, wg as nat) =~= wg_pending(prev, wg as nat));
        }
    }
}

/// Every entry of `pending` with `warpgroup == wg` appears in `wg_pending(pending, wg)`.
pub proof fn lemma_filter_elem_in(pending: Seq<PendingWgmma>, wg: nat, i: int)
    requires
        0 <= i < pending.len(),
        pending[i].warpgroup == wg,
    ensures
        exists|k: int|
            0 <= k < wg_pending(pending, wg).len() && wg_pending(pending, wg)[k] == pending[i],
    decreases pending.len(),
{
    reveal(Seq::filter);
    if i == pending.len() - 1 {
        assert(wg_pending(pending, wg).last() == pending[i]);
    } else {
        lemma_filter_elem_in(pending.drop_last(), wg, i);
        let prev = wg_pending(pending.drop_last(), wg);
        let k = choose|k: int| 0 <= k < prev.len() && prev[k] == pending[i];
        assert(wg_pending(pending, wg)[k] == prev[k]);
    }
}

/// Every entry of `wg_pending(pending, wg)` originates from an index in `pending`.
pub proof fn lemma_filter_elem_orig(pending: Seq<PendingWgmma>, wg: nat, k: int) -> (i: int)
    requires
        0 <= k < wg_pending(pending, wg).len(),
    ensures
        0 <= i < pending.len(),
        pending[i] == wg_pending(pending, wg)[k],
    decreases pending.len(),
{
    reveal(Seq::filter);
    let prev = pending.drop_last();
    let last = pending.last();
    if last.warpgroup == wg && k == wg_pending(prev, wg).len() {
        (pending.len() - 1) as int
    } else {
        lemma_filter_elem_orig(prev, wg, k)
    }
}

/// Every entry remaining after retiring `wg` originates from an index in `pending`.
pub proof fn lemma_filter_retire_orig(
    pending: Seq<PendingWgmma>,
    wg: int,
    cutoff: nat,
    k: int,
) -> (i: int)
    requires
        0 <= k < pending.filter(|p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff)).len(),
    ensures
        0 <= i < pending.len(),
        pending[i] == pending.filter(|p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff))[k],
    decreases pending.len(),
{
    reveal(Seq::filter);
    let prev = pending.drop_last();
    let last = pending.last();
    let rem_prev = prev.filter(|p: PendingWgmma| !wgmma_is_retired(p, wg, cutoff));
    if !wgmma_is_retired(last, wg, cutoff) && k == rem_prev.len() {
        (pending.len() - 1) as int
    } else {
        lemma_filter_retire_orig(prev, wg, cutoff, k)
    }
}

/// Non-simplifiable E-graph trigger term injector (never stripped by Verus).
pub proof fn touch<T>(x: T) {
}

/// Converse of `lemma_regf32_seq_set_contains`: membership yields an index in `regs`.
pub proof fn lemma_regf32_seq_set_in(regs: Seq<verikernel_model::ir::RegF32>, id: u32) -> (k: int)
    requires
        regf32_seq_set(regs).contains(id),
    ensures
        0 <= k < regs.len(),
        regs[k].id == id,
    decreases regs.len(),
{
    if regs.last().id == id {
        (regs.len() - 1) as int
    } else {
        lemma_regf32_seq_set_in(regs.drop_last(), id)
    }
}

} // verus!
