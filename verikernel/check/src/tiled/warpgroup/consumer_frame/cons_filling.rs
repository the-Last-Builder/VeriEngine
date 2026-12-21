//! Outstanding transfers survive a consumer step.
use super::super::plan_geo::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::cons_helpers::*;
use super::cons_slot_intro::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Proves the `SlotPhase::Filling` trigger-sensitive sub-clauses of `wg_slots_inv`
/// for one slot `si` when `pending_loads`, `smem_*`, `barrier_phase_vclock`, and `barriers[fm]`
/// (modulo `observed` monotonicity) are preserved.
pub proof fn lemma_cons_filling_slot_preserved(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    si: nat,
)
    requires
        wg_slots_inv(ctx, plan, pre, g),
        g.bar_done && plan.layout.stages >= 2 && si < plan.layout.stages as nat,
        post.pending_loads == pre.pending_loads,
        ({
            let lay = plan.layout;
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            &&& post.barriers[fm].address == pre.barriers[fm].address
            &&& post.barriers[fm].expected == pre.barriers[fm].expected
            &&& post.barriers[fm].generation == pre.barriers[fm].generation
            &&& post.barriers[fm].pending == pre.barriers[fm].pending
            &&& post.barriers[fm].debt == pre.barriers[fm].debt
            &&& (pre.barriers[fm].observed ==> post.barriers[fm].observed)
            &&& (forall|ep: nat|
                ep < pre.barriers[em].generation ==> #[trigger] post.barrier_phase_vclock.get(
                    (em, ep),
                ) == pre.barrier_phase_vclock.get((em, ep)))
            &&& (forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) ==> {
                    &&& (#[trigger] post.smem_last_reads.get(a)) == pre.smem_last_reads.get(a)
                    &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                })
        }),
    ensures
        ({
            let lay = plan.layout;
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            match g.slots[si as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
                    let need_a = a_issued && !a_done;
                    let need_b = b_issued && !b_done;
                    &&& (!tx_funded ==> post.barriers[fm].observed && post.barriers[fm].pending
                        == 1)
                    &&& (tx_funded ==> post.barriers[fm].pending == 0 && post.barriers[fm].debt > 0)
                    &&& (!need_a && !need_b ==> {
                        let rem_a: nat = if !a_issued {
                            lay.a_bytes as nat
                        } else {
                            0nat
                        };
                        let rem_b: nat = if !b_issued {
                            lay.b_bytes as nat
                        } else {
                            0nat
                        };
                        if !tx_funded {
                            post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((
                            lay.b_bytes as int) - (rem_b as int)))
                        } else {
                            post.barriers[fm].debt == (rem_a as int) + (rem_b as int)
                        }
                    })
                    &&& (need_a && !need_b ==> forall|ia: int|
                        0 <= ia < post.pending_loads.len() && (
                        #[trigger] post.pending_loads[ia]).smem_addr == sa ==> {
                            let rem_a = post.pending_loads[ia].remaining_bytes;
                            let rem_b: nat = if !b_issued {
                                lay.b_bytes as nat
                            } else {
                                0nat
                            };
                            if !tx_funded {
                                post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int))
                                    + ((lay.b_bytes as int) - (rem_b as int)))
                            } else {
                                post.barriers[fm].debt == (rem_a as int) + (rem_b as int)
                            }
                        })
                    &&& (!need_a && need_b ==> forall|ib: int|
                        0 <= ib < post.pending_loads.len() && (
                        #[trigger] post.pending_loads[ib]).smem_addr == sb ==> {
                            let rem_a: nat = if !a_issued {
                                lay.a_bytes as nat
                            } else {
                                0nat
                            };
                            let rem_b = post.pending_loads[ib].remaining_bytes;
                            if !tx_funded {
                                post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int))
                                    + ((lay.b_bytes as int) - (rem_b as int)))
                            } else {
                                post.barriers[fm].debt == (rem_a as int) + (rem_b as int)
                            }
                        })
                    &&& (need_a && need_b ==> forall|ia: int, ib: int|
                        0 <= ia < post.pending_loads.len() && (
                        #[trigger] post.pending_loads[ia]).smem_addr == sa && 0 <= ib
                            < post.pending_loads.len() && (
                        #[trigger] post.pending_loads[ib]).smem_addr == sb ==> {
                            let rem_a = post.pending_loads[ia].remaining_bytes;
                            let rem_b = post.pending_loads[ib].remaining_bytes;
                            if !tx_funded {
                                post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int))
                                    + ((lay.b_bytes as int) - (rem_b as int)))
                            } else {
                                post.barriers[fm].debt == (rem_a as int) + (rem_b as int)
                            }
                        })
                    &&& (forall|a: int|
                        sa <= a < sa + (lay.a_bytes as int) ==> {
                            &&& (!a_done && epoch == 0
                                ==> !#[trigger] post.smem_tma_sync.dom().contains(a))
                            &&& (!a_done && post.smem_tma_sync.dom().contains(a)
                                ==> post.smem_tma_sync[a].0 == fm && post.smem_tma_sync[a].1
                                < epoch)
                        })
                    &&& (forall|a: int|
                        sa <= a < sa + (lay.a_bytes as int) ==> {
                            &&& (a_done ==> !#[trigger] post.smem_last_reads.dom().contains(a))
                            &&& (!a_done ==> (epoch == 0 ==> !post.smem_tma_sync.dom().contains(a)
                                && !post.smem_last_reads.dom().contains(a)) && (
                            post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a].0 == fm
                                && post.smem_tma_sync[a].1 < epoch) && (
                            post.smem_last_reads.dom().contains(a) ==> epoch > 0 && forall|r: nat|
                             #[trigger]
                                post.smem_last_reads[a].dom().contains(r) ==> (r as int)
                                    < ctx.n_threads() && post.smem_last_reads[a][r]
                                    <= post.barrier_phase_vclock[(
                                    em,
                                    (epoch - 1) as nat,
                                )][r as int]))
                        })
                    &&& (forall|a: int|
                        sb <= a < sb + (lay.b_bytes as int) ==> {
                            &&& (!b_done && epoch == 0
                                ==> !#[trigger] post.smem_tma_sync.dom().contains(a))
                            &&& (!b_done && post.smem_tma_sync.dom().contains(a)
                                ==> post.smem_tma_sync[a].0 == fm && post.smem_tma_sync[a].1
                                < epoch)
                        })
                    &&& (forall|a: int|
                        sb <= a < sb + (lay.b_bytes as int) ==> {
                            &&& (b_done ==> !#[trigger] post.smem_last_reads.dom().contains(a))
                            &&& (!b_done ==> (epoch == 0 ==> !post.smem_tma_sync.dom().contains(a)
                                && !post.smem_last_reads.dom().contains(a)) && (
                            post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a].0 == fm
                                && post.smem_tma_sync[a].1 < epoch) && (
                            post.smem_last_reads.dom().contains(a) ==> epoch > 0 && forall|r: nat|
                             #[trigger]
                                post.smem_last_reads[a].dom().contains(r) ==> (r as int)
                                    < ctx.n_threads() && post.smem_last_reads[a][r]
                                    <= post.barrier_phase_vclock[(
                                    em,
                                    (epoch - 1) as nat,
                                )][r as int]))
                        })
                },
                _ => true,
            }
        }),
{
    reveal(wg_slots_inv);
    let lay = plan.layout;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    assert(pre.barriers[fm].address == fm);
    match g.slots[si as int] {
        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
            let need_a = a_issued && !a_done;
            let need_b = b_issued && !b_done;
            let ia0: int = if need_a {
                choose|ia: int|
                    0 <= ia < pre.pending_loads.len() && (
                    #[trigger] pre.pending_loads[ia]).smem_addr == sa
            } else {
                0int
            };
            let ib0: int = if need_b {
                choose|ib: int|
                    0 <= ib < pre.pending_loads.len() && (
                    #[trigger] pre.pending_loads[ib]).smem_addr == sb
            } else {
                0int
            };
            assert(wg_keep_load(pre.pending_loads[ia0]) && wg_keep_load(pre.pending_loads[ib0]))
                by {
                reveal(wg_keep_load);
            }
            if !tx_funded {
                assert(post.barriers[fm].observed && post.barriers[fm].pending == 1);
            } else {
                assert(post.barriers[fm].pending == 0 && post.barriers[fm].debt > 0);
            }
            if !need_a && !need_b {
                let rem_a: nat = if !a_issued {
                    lay.a_bytes as nat
                } else {
                    0nat
                };
                let rem_b: nat = if !b_issued {
                    lay.b_bytes as nat
                } else {
                    0nat
                };
                if !tx_funded {
                    assert(post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((
                    lay.b_bytes as int) - (rem_b as int))));
                } else {
                    assert(post.barriers[fm].debt == (rem_a as int) + (rem_b as int));
                }
            } else if need_a && !need_b {
                assert forall|ia: int|
                    0 <= ia < post.pending_loads.len() && (
                    #[trigger] post.pending_loads[ia]).smem_addr == sa implies {
                    let rem_a = post.pending_loads[ia].remaining_bytes;
                    let rem_b: nat = if !b_issued {
                        lay.b_bytes as nat
                    } else {
                        0nat
                    };
                    if !tx_funded {
                        post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((
                        lay.b_bytes as int) - (rem_b as int)))
                    } else {
                        post.barriers[fm].debt == (rem_a as int) + (rem_b as int)
                    }
                } by {
                    assert(wg_keep_load(pre.pending_loads[ia]) && wg_keep_load(
                        pre.pending_loads[0],
                    )) by {
                        reveal(wg_keep_load);
                    }
                }
            } else if !need_a && need_b {
                assert forall|ib: int|
                    0 <= ib < post.pending_loads.len() && (
                    #[trigger] post.pending_loads[ib]).smem_addr == sb implies {
                    let rem_a: nat = if !a_issued {
                        lay.a_bytes as nat
                    } else {
                        0nat
                    };
                    let rem_b = post.pending_loads[ib].remaining_bytes;
                    if !tx_funded {
                        post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((
                        lay.b_bytes as int) - (rem_b as int)))
                    } else {
                        post.barriers[fm].debt == (rem_a as int) + (rem_b as int)
                    }
                } by {
                    assert(wg_keep_load(pre.pending_loads[0]) && wg_keep_load(
                        pre.pending_loads[ib],
                    )) by {
                        reveal(wg_keep_load);
                    }
                }
            } else {
                assert forall|ia: int, ib: int|
                    0 <= ia < post.pending_loads.len() && (
                    #[trigger] post.pending_loads[ia]).smem_addr == sa && 0 <= ib
                        < post.pending_loads.len() && (#[trigger] post.pending_loads[ib]).smem_addr
                        == sb implies {
                    let rem_a = post.pending_loads[ia].remaining_bytes;
                    let rem_b = post.pending_loads[ib].remaining_bytes;
                    if !tx_funded {
                        post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((
                        lay.b_bytes as int) - (rem_b as int)))
                    } else {
                        post.barriers[fm].debt == (rem_a as int) + (rem_b as int)
                    }
                } by {
                    assert(wg_keep_load(pre.pending_loads[ia]) && wg_keep_load(
                        pre.pending_loads[ib],
                    )) by {
                        reveal(wg_keep_load);
                    }
                }
            }
            assert forall|a: int| sa <= a < sa + (lay.a_bytes as int) implies {
                &&& (!a_done && epoch == 0 ==> !#[trigger] post.smem_tma_sync.dom().contains(a))
                &&& (!a_done && post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a].0
                    == fm && post.smem_tma_sync[a].1 < epoch)
            } by {
                assert(post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                    && post.smem_last_reads.dom().contains(a) == pre.smem_last_reads.dom().contains(
                    a,
                ));
            }
            assert forall|a: int| sa <= a < sa + (lay.a_bytes as int) implies {
                &&& (a_done ==> !#[trigger] post.smem_last_reads.dom().contains(a))
                &&& (!a_done ==> (epoch == 0 ==> !post.smem_tma_sync.dom().contains(a)
                    && !post.smem_last_reads.dom().contains(a)) && (
                post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a].0 == fm
                    && post.smem_tma_sync[a].1 < epoch) && (post.smem_last_reads.dom().contains(a)
                    ==> epoch > 0 && forall|r: nat| #[trigger]
                    post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                        && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                        em,
                        (epoch - 1) as nat,
                    )][r as int]))
            } by {
                assert(post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                    && post.smem_last_reads.dom().contains(a) == pre.smem_last_reads.dom().contains(
                    a,
                ));
                if epoch > 0 {
                    assert(pre.barrier_phase_vclock.dom().contains((em, (epoch - 1) as nat)));
                    assert(post.barrier_phase_vclock.get((em, (epoch - 1) as nat))
                        == pre.barrier_phase_vclock.get((em, (epoch - 1) as nat)));
                }
            }
            assert forall|a: int| sb <= a < sb + (lay.b_bytes as int) implies {
                &&& (!b_done && epoch == 0 ==> !#[trigger] post.smem_tma_sync.dom().contains(a))
                &&& (!b_done && post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a].0
                    == fm && post.smem_tma_sync[a].1 < epoch)
            } by {
                assert(post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                    && post.smem_last_reads.dom().contains(a) == pre.smem_last_reads.dom().contains(
                    a,
                ));
            }
            assert forall|a: int| sb <= a < sb + (lay.b_bytes as int) implies {
                &&& (b_done ==> !#[trigger] post.smem_last_reads.dom().contains(a))
                &&& (!b_done ==> (epoch == 0 ==> !post.smem_tma_sync.dom().contains(a)
                    && !post.smem_last_reads.dom().contains(a)) && (
                post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a].0 == fm
                    && post.smem_tma_sync[a].1 < epoch) && (post.smem_last_reads.dom().contains(a)
                    ==> epoch > 0 && forall|r: nat| #[trigger]
                    post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                        && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                        em,
                        (epoch - 1) as nat,
                    )][r as int]))
            } by {
                assert(post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                    && post.smem_last_reads.dom().contains(a) == pre.smem_last_reads.dom().contains(
                    a,
                ));
                if epoch > 0 {
                    assert(pre.barrier_phase_vclock.dom().contains((em, (epoch - 1) as nat)));
                    assert(post.barrier_phase_vclock.get((em, (epoch - 1) as nat))
                        == pre.barrier_phase_vclock.get((em, (epoch - 1) as nat)));
                }
            }
        },
        _ => {},
    }
}

} // verus!
