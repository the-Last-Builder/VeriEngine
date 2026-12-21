//! Counts and remaining bytes for pending loads and their ring slots.
use super::prefetch_ring::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Helper: `pf_pending_rem_at` & `pf_pending_cnt_at` on `push`.
pub proof fn lemma_pf_pending_push(loads: Seq<PendingTmaLoad>, ld: PendingTmaLoad, addr: int)
    ensures
        pf_pending_rem_at(loads.push(ld), addr) == pf_pending_rem_at(loads, addr) + if ld.smem_addr
            == addr {
            ld.remaining_bytes
        } else {
            0nat
        },
        pf_pending_cnt_at(loads.push(ld), addr) == pf_pending_cnt_at(loads, addr) + if ld.smem_addr
            == addr {
            1nat
        } else {
            0nat
        },
{
    assert(loads.push(ld).drop_last() =~= loads);
}

/// Helper: `pf_pending_rem_at` & `pf_pending_cnt_at` on `remove(idx)`.
pub proof fn lemma_pf_pending_remove(loads: Seq<PendingTmaLoad>, idx: int, addr: int)
    requires
        0 <= idx < loads.len(),
    ensures
        pf_pending_rem_at(loads.remove(idx), addr) + (if loads[idx].smem_addr == addr {
            loads[idx].remaining_bytes
        } else {
            0nat
        }) == pf_pending_rem_at(loads, addr),
        pf_pending_cnt_at(loads.remove(idx), addr) + (if loads[idx].smem_addr == addr {
            1nat
        } else {
            0nat
        }) == pf_pending_cnt_at(loads, addr),
    decreases loads.len(),
{
    let n = loads.len();
    if idx == n - 1 {
        assert(loads.remove(idx) =~= loads.drop_last());
    } else {
        assert(loads.remove(idx).drop_last() =~= loads.drop_last().remove(idx));
        assert(loads.remove(idx).last() == loads.last());
        lemma_pf_pending_remove(loads.drop_last(), idx, addr);
    }
}

/// Helper: `pf_pending_rem_at` & `pf_pending_cnt_at` on `update(idx, ld2)` with same `smem_addr`.
pub proof fn lemma_pf_pending_update(
    loads: Seq<PendingTmaLoad>,
    idx: int,
    ld2: PendingTmaLoad,
    addr: int,
)
    requires
        0 <= idx < loads.len(),
        ld2.smem_addr == loads[idx].smem_addr,
    ensures
        pf_pending_rem_at(loads.update(idx, ld2), addr) + (if loads[idx].smem_addr == addr {
            loads[idx].remaining_bytes
        } else {
            0nat
        }) == pf_pending_rem_at(loads, addr) + (if ld2.smem_addr == addr {
            ld2.remaining_bytes
        } else {
            0nat
        }),
        pf_pending_cnt_at(loads.update(idx, ld2), addr) == pf_pending_cnt_at(loads, addr),
    decreases loads.len(),
{
    let n = loads.len();
    if idx == n - 1 {
        assert(loads.update(idx, ld2).drop_last() =~= loads.drop_last());
    } else {
        assert(loads.update(idx, ld2).drop_last() =~= loads.drop_last().update(idx, ld2));
        assert(loads.update(idx, ld2).last() == loads.last());
        lemma_pf_pending_update(loads.drop_last(), idx, ld2, addr);
    }
}

/// Helper: `pf_slots_pending_total` on updating one slot.
pub proof fn lemma_pf_slots_pending_update(slots: Seq<PfSlot>, idx: int, sl2: PfSlot)
    requires
        0 <= idx < slots.len(),
    ensures
        pf_slots_pending_total(slots.update(idx, sl2)) + (if slots[idx].active && slots[idx].a_st
            == 1 {
            1nat
        } else {
            0nat
        }) + (if slots[idx].active && slots[idx].b_st == 1 {
            1nat
        } else {
            0nat
        }) == pf_slots_pending_total(slots) + (if sl2.active && sl2.a_st == 1 {
            1nat
        } else {
            0nat
        }) + (if sl2.active && sl2.b_st == 1 {
            1nat
        } else {
            0nat
        }),
    decreases slots.len(),
{
    let n = slots.len();
    if idx == n - 1 {
        assert(slots.update(idx, sl2).drop_last() =~= slots.drop_last());
    } else {
        assert(slots.update(idx, sl2).drop_last() =~= slots.drop_last().update(idx, sl2));
        assert(slots.update(idx, sl2).last() == slots.last());
        lemma_pf_slots_pending_update(slots.drop_last(), idx, sl2);
    }
}

/// Zero pending count at `addr` implies zero remaining bytes at `addr`.
pub proof fn lemma_pf_pending_cnt_zero_rem(loads: Seq<PendingTmaLoad>, addr: int)
    requires
        pf_pending_cnt_at(loads, addr) == 0,
    ensures
        pf_pending_rem_at(loads, addr) == 0,
    decreases loads.len(),
{
    if loads.len() > 0 {
        lemma_pf_pending_cnt_zero_rem(loads.drop_last(), addr);
    }
}

} // verus!
