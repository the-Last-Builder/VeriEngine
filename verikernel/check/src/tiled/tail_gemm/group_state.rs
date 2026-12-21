//! CTA-wide publication of the next PC, acquisition set and clock.
use super::collective_times::*;
use super::inflight::*;
use super::simulation::*;
use super::timeline::*;

verus! {

pub open spec fn registers(pre: CtaState, pc: nat) -> Seq<ThreadState> {
    let leader = 0int;
    Seq::new(
        pre.threads.len(),
        |t: int|
            if leader <= t < leader + 128 {
                spec_with_pc(pre.threads[t], pc + 1)
            } else {
                pre.threads[t]
            },
    )
}

pub open spec fn clocks(pre: CtaState) -> Seq<Seq<nat>> {
    let leader = 0int;
    let n = pre.threads.len();
    let vc_wg = vclock_join_range(pre.vclock, leader, leader + 128, n);
    let vc_after = vc_wg.update(leader, vc_wg[leader] + 1);
    Seq::new(
        n,
        |t: int|
            if leader <= t < leader + 128 {
                vc_after
            } else {
                pre.vclock[t]
            },
    )
}

pub open spec fn acquired(pre: CtaState) -> Seq<Map<int, nat>> {
    let leader = 0int;
    let acq = tma_acq_join_range(pre.tma_acquired, leader, leader + 128);
    Seq::new(
        pre.threads.len(),
        |t: int|
            if leader <= t < leader + 128 {
                acq
            } else {
                pre.tma_acquired[t]
            },
    )
}

pub open spec fn tagged(pre: CtaState) -> Seq<PendingWgmma> {
    let g = 0int;
    let gid = pre.next_wgmma_group[g];
    Seq::new(
        pre.pending_wgmmas.len(),
        |i: int|
            if pre.pending_wgmmas[i].warpgroup == g as nat
                && pre.pending_wgmmas[i].group_id is None {
                PendingWgmma { group_id: Some(gid), ..pre.pending_wgmmas[i] }
            } else {
                pre.pending_wgmmas[i]
            },
    )
}

pub open spec fn advance_all(x: CtaState, i: nat) -> CtaState {
    CtaState { threads: registers(x, i), vclock: clocks(x), tma_acquired: acquired(x), ..x }
}

pub proof fn synchronize(x: CtaState, pc: nat)
    requires
        cta_state_shapes(x, 128),
        uniform(x),
    ensures
        cta_state_shapes(advance_all(x, pc), 128),
        clocks(x) == collective_clock(x, true),
        poised(advance_all(x, pc), pc + 1),
        acquired(x) == x.tma_acquired,
        uniform(advance_all(x, pc)),
        forall|t: int|
            0 <= t < 128 ==> (#[trigger] registers(x, pc)[t]) == spec_with_pc(x.threads[t], pc + 1),
{
    assert(clocks(x) =~= collective_clock(x, true));
    uniform_join(x.vclock, x.tma_acquired, 128);
    let c = joined(x);
    assert(c.len() == 128);
    assert forall|t: int| 0 <= t < 128 implies (#[trigger] clocks(x)[t]).len() == 128 by {}
    assert(acquired(x) =~= x.tma_acquired);
}

pub open spec fn issued(x: CtaState, pc: nat, q: PendingWgmma) -> CtaState {
    CtaState {
        pending_wgmmas: x.pending_wgmmas.push(q),
        wgmma_ordinal: x.wgmma_ordinal.update(0, x.wgmma_ordinal[0] + 1),
        ..advance_all(x, pc)
    }
}

pub open spec fn committed(x: CtaState, pc: nat) -> CtaState {
    CtaState {
        pending_wgmmas: tagged(x),
        next_wgmma_group: x.next_wgmma_group.update(0, x.next_wgmma_group[0] + 1),
        ..advance_all(x, pc)
    }
}

} // verus!
