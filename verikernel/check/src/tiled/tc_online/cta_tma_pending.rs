//! Remaining transaction bytes after issuing, advancing or completing a load.
use super::cta_inv_base::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// `tc_pending_rem` across `Seq::push`.
pub proof fn lemma_pending_rem_push(loads: Seq<PendingTmaLoad>, ld: PendingTmaLoad, mb: int)
    ensures
        tc_pending_rem(loads.push(ld), mb) == tc_pending_rem(loads, mb) + (if ld.mbar_addr == mb {
            ld.remaining_bytes
        } else {
            0nat
        }),
{
    let pushed = loads.push(ld);
    assert(pushed.len() == loads.len() + 1 && pushed.last() == ld && pushed.drop_last() =~= loads);
}

/// If no pending load targets `mb`, `tc_pending_rem(loads, mb) == 0`.
pub proof fn lemma_pending_rem_zero_no_mb(loads: Seq<PendingTmaLoad>, mb: int)
    requires
        forall|i: int| 0 <= i < loads.len() ==> (#[trigger] loads[i]).mbar_addr != mb,
    ensures
        tc_pending_rem(loads, mb) == 0,
    decreases loads.len(),
{
    if loads.len() > 0 {
        let dl = loads.drop_last();
        assert(loads.last() == loads[loads.len() - 1]);
        assert forall|i: int| 0 <= i < dl.len() implies (#[trigger] dl[i]).mbar_addr != mb by {
            assert(dl[i] == loads[i]);
        }
        lemma_pending_rem_zero_no_mb(dl, mb);
    }
}

/// Any pending load targeting `mb` lower-bounds `tc_pending_rem(loads, mb)`.
pub proof fn lemma_pending_rem_pos_of_elem(loads: Seq<PendingTmaLoad>, idx: int, mb: int)
    requires
        0 <= idx < loads.len(),
        loads[idx].mbar_addr == mb,
    ensures
        tc_pending_rem(loads, mb) >= loads[idx].remaining_bytes,
    decreases loads.len(),
{
    if idx < loads.len() - 1 {
        let dl = loads.drop_last();
        assert(dl[idx] == loads[idx]);
        lemma_pending_rem_pos_of_elem(dl, idx, mb);
    } else {
        assert(loads.last() == loads[idx]);
    }
}

/// `tc_pending_rem` across a partial `remaining_bytes` update at `idx`.
pub proof fn lemma_pending_rem_update(loads: Seq<PendingTmaLoad>, idx: int, rem: nat, mb: int)
    requires
        0 <= idx < loads.len(),
        rem <= loads[idx].remaining_bytes,
    ensures
        ({
            let ld = loads[idx];
            let delta = if ld.mbar_addr == mb {
                (ld.remaining_bytes - rem) as nat
            } else {
                0nat
            };
            let next = loads.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld });
            tc_pending_rem(loads, mb) >= delta && tc_pending_rem(next, mb) + delta
                == tc_pending_rem(loads, mb)
        }),
    decreases loads.len(),
{
    let ld = loads[idx];
    let next = loads.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld });
    if idx == loads.len() - 1 {
        assert(loads.last() == ld && next.last() == PendingTmaLoad { remaining_bytes: rem, ..ld });
        assert(next.drop_last() =~= loads.drop_last());
    } else {
        let dl = loads.drop_last();
        assert(dl[idx] == ld && next.last() == loads.last());
        assert(next.drop_last() =~= dl.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld }));
        lemma_pending_rem_update(dl, idx, rem, mb);
    }
}

/// `tc_pending_rem` across `Seq::remove(idx)` on load completion.
pub proof fn lemma_pending_rem_remove(loads: Seq<PendingTmaLoad>, idx: int, mb: int)
    requires
        0 <= idx < loads.len(),
    ensures
        ({
            let ld = loads[idx];
            let delta = if ld.mbar_addr == mb {
                ld.remaining_bytes
            } else {
                0nat
            };
            tc_pending_rem(loads, mb) >= delta && tc_pending_rem(loads.remove(idx), mb) + delta
                == tc_pending_rem(loads, mb)
        }),
    decreases loads.len(),
{
    let ld = loads[idx];
    let rem_seq = loads.remove(idx);
    if idx == loads.len() - 1 {
        assert(loads.last() == ld && rem_seq =~= loads.drop_last());
    } else {
        let dl = loads.drop_last();
        assert(dl[idx] == ld && rem_seq.len() == loads.len() - 1 && rem_seq.last() == loads.last());
        assert(rem_seq.drop_last() =~= dl.remove(idx));
        lemma_pending_rem_remove(dl, idx, mb);
    }
}

} // verus!
