//! Async TMA G2S `wg_slots_inv` preservation via single-slot `wg_slot_clause`
//! lemmas (`lemma_tma_service_slot_self`, `lemma_tma_service_slot_other`, and
//! `lemma_tma_service_slots`) -- zero `reveal(wg_slots_inv)` mixed with transitions!
use super::super::slot_inv_base::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
use super::tma_g2s_slot_self::*;
use super::tma_helpers::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Preserve `wg_slot_clause` for the serviced slot `s.si` (zero `forall|s0|` quantifiers!).
proof fn lemma_tma_service_slot_self(ctx: WgCtx, plan: WgPlan, s: G2sStep)
    requires
        s.g.bar_done && plan.layout.cons_threads() > 0 && s.si < plan.layout.stages as nat,
        s.g.slots.len() == plan.layout.stages as nat,
        g2s_slots_step(s.pre, s.post, s.idx),
        g2s_tiles_preserved(ctx, plan, s.pre, s.post, s.idx),
        g2s_self_disjoint(ctx, plan, s.si),
        wg_slot_clause(ctx, plan, s.pre, s.g, s.si),
        s.pre.barriers.dom().contains(plan.layout.empty_bar_addr(&ctx.l, ctx.place(), s.si)),
        forall|i: int|
            0 <= i < s.pre.pending_loads.len() ==> (
            #[trigger] s.pre.pending_loads[i]).remaining_bytes > 0,
        forall|i: int, j: int|
            0 <= i < j < s.pre.pending_loads.len() ==> s.pre.pending_loads[i].smem_addr
                != s.pre.pending_loads[j].smem_addr,
        ({
            let lay = plan.layout;
            let ld = s.pre.pending_loads[s.idx];
            let is_a = ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), s.si);
            let rem_zero = s.post.pending_loads.len() < s.pre.pending_loads.len();
            &&& ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), s.si)
            &&& (is_a || ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), s.si))
            &&& (if is_a {
                ld.total_bytes == lay.a_bytes as nat
            } else {
                ld.total_bytes == lay.b_bytes as nat
            })
            &&& s.g2 == (WgGhost {
                slots: s.g.slots.update(
                    s.si as int,
                    g2s_next_slot(s.g.slots[s.si as int], lay.cons_threads(), is_a, rem_zero),
                ),
                ..s.g
            })
            &&& match s.g.slots[s.si as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                    ld.generation == epoch && if is_a {
                        a_issued && !a_done
                    } else {
                        b_issued && !b_done
                    }
                },
                _ => false,
            }
        }),
    ensures
        wg_slot_clause(ctx, plan, s.post, s.g2, s.si),
{
    hide(slot_laps_done);
    hide(wg_prod_issued_k);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    reveal(wg_slot_clause);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let cth = lay.cons_threads();
    let (pre, post, g, g2, idx, si) = (s.pre, s.post, s.g, s.g2, s.idx, s.si);
    let ld = pre.pending_loads[idx];
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let is_a = ld.smem_addr == sa;
    let rem_zero = post.pending_loads.len() < pre.pending_loads.len();
    assert(wg_prod_issued_k(pcs, g2, post, 0) == wg_prod_issued_k(pcs, g, pre, 0)) by {
        reveal(wg_prod_issued_k);
    };
    assert forall|ct: int| 0 <= ct < cth implies wg_cons_done_k(pcs, g2, post, ct)
        == wg_cons_done_k(pcs, g, pre, ct) by {
        reveal(wg_cons_done_k);
    };
    assert forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
        lay.b_bytes as int)) implies !#[trigger] post.smem_last_write.dom().contains(a)
        && !post.smem_unpublished_generic.dom().contains(a) by {
        reveal(g2s_rem0_smem_meta);
        let _ = pre.smem_last_write.dom().contains(a);
    };
    match g.slots[si as int] {
        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
            let k = epoch * stgs + si;
            assert(k % stgs == si) by {
                assert(k as int == (stgs as int) * (epoch as int) + (si as int))
                    by (nonlinear_arith)
                    requires
                        k == epoch * stgs + si,
                ;
                vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(
                    epoch as int,
                    si as int,
                    stgs as int,
                );
                vstd::arithmetic::div_mod::lemma_small_mod(si, stgs);
            };
            let old_ia = if a_issued && !a_done {
                choose|ia: int|
                    0 <= ia < pre.pending_loads.len() && (
                    #[trigger] pre.pending_loads[ia]).smem_addr == sa
            } else {
                0int
            };
            let old_ib = if b_issued && !b_done {
                choose|ib: int|
                    0 <= ib < pre.pending_loads.len() && (
                    #[trigger] pre.pending_loads[ib]).smem_addr == sb
            } else {
                0int
            };
            let _ = (pre.pending_loads[old_ia], pre.pending_loads[old_ib]);
            if is_a {
                assert(old_ia == idx);
            } else {
                assert(old_ib == idx);
            }
            if is_a && b_issued && !b_done {
                let _ = (pre.pending_loads[old_ib], pre.pending_loads[idx]);
                let new_ib = if !rem_zero || old_ib < idx {
                    old_ib
                } else {
                    old_ib - 1
                };
                assert(post.pending_loads[new_ib].smem_addr == sb);
            }
            if !is_a && a_issued && !a_done {
                let _ = (pre.pending_loads[old_ia], pre.pending_loads[idx]);
                let new_ia = if !rem_zero || old_ia < idx {
                    old_ia
                } else {
                    old_ia - 1
                };
                assert(post.pending_loads[new_ia].smem_addr == sa);
            }
            if g2.slots[si as int] is Readable {
                let arr = g2.slots[si as int]->Readable_arrived;
                lemma_wg_count_false_all_false(cth);
                assert forall|ct: int| 0 <= ct < cth implies {
                    let _ = #[trigger] arr[ct];
                    wg_cons_done_k(pcs, g2, post, ct) == wg_cons_done_k(pcs, g, pre, ct)
                } by {};
                assert forall|a: int|
                    (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
                    lay.b_bytes as int)) implies !#[trigger] post.smem_last_reads.dom().contains(
                    a,
                ) by {
                    reveal(g2s_rem0_smem_meta);
                    let _ = pre.smem_last_reads.dom().contains(a);
                };
            } else {
                let na = a_done || (rem_zero && is_a);
                let nb = b_done || (rem_zero && !is_a);
                assert forall|ia: int, ib: int|
                    #![trigger post.pending_loads[ia], post.pending_loads[ib]]
                    ((a_issued && !na) ==> (0 <= ia < post.pending_loads.len()
                        && post.pending_loads[ia].smem_addr == sa)) && ((b_issued && !nb) ==> (0
                        <= ib < post.pending_loads.len() && post.pending_loads[ib].smem_addr
                        == sb)) implies {
                    let rem_a: nat = if !a_issued {
                        lay.a_bytes as nat
                    } else if na {
                        0nat
                    } else {
                        post.pending_loads[ia].remaining_bytes
                    };
                    let rem_b: nat = if !b_issued {
                        lay.b_bytes as nat
                    } else if nb {
                        0nat
                    } else {
                        post.pending_loads[ib].remaining_bytes
                    };
                    if !tx_funded {
                        post.barriers[fm].observed && post.barriers[fm].pending == 1
                            && post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int))
                            + ((lay.b_bytes as int) - (rem_b as int)))
                    } else {
                        post.barriers[fm].pending == 0 && post.barriers[fm].debt == (rem_a as int)
                            + (rem_b as int) && post.barriers[fm].debt > 0
                    }
                } by {
                    let _ = (pre.pending_loads[old_ia], pre.pending_loads[old_ib]);
                    if a_issued && !na {
                        let oia = if !rem_zero || ia < idx {
                            ia
                        } else {
                            ia + 1
                        };
                        let _ = (pre.pending_loads[oia], pre.pending_loads[old_ia]);
                        assert(oia == old_ia);
                    }
                    if b_issued && !nb {
                        let oib = if !rem_zero || ib < idx {
                            ib
                        } else {
                            ib + 1
                        };
                        let _ = (pre.pending_loads[oib], pre.pending_loads[old_ib]);
                        assert(oib == old_ib);
                    }
                };
                assert forall|a: int|
                    sa <= a < sa + (lay.a_bytes as int)
                        && #[trigger] post.smem_tma_sync.dom().contains(a) && !na implies (epoch > 0
                    && post.smem_tma_sync[a].0 == fm && post.smem_tma_sync[a].1 < epoch) by {
                    reveal(g2s_rem0_smem_meta);
                    let _ = pre.smem_last_reads.dom().contains(a);
                };
                assert forall|a: int|
                    sb <= a < sb + (lay.b_bytes as int)
                        && #[trigger] post.smem_tma_sync.dom().contains(a) && !nb implies (epoch > 0
                    && post.smem_tma_sync[a].0 == fm && post.smem_tma_sync[a].1 < epoch) by {
                    reveal(g2s_rem0_smem_meta);
                    let _ = pre.smem_last_reads.dom().contains(a);
                };
                assert forall|a: int| sa <= a < sa + (lay.a_bytes as int) implies {
                    &&& (na ==> !#[trigger] post.smem_last_reads.dom().contains(a))
                    &&& (!na ==> (epoch == 0 ==> !post.smem_tma_sync.dom().contains(a)
                        && !post.smem_last_reads.dom().contains(a)) && (
                    post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a].0 == fm
                        && post.smem_tma_sync[a].1 < epoch) && (post.smem_last_reads.dom().contains(
                        a,
                    ) ==> epoch > 0 && forall|r: nat| #[trigger]
                        post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                            && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                            em,
                            (epoch - 1) as nat,
                        )][r as int]))
                } by {
                    reveal(g2s_rem0_smem_meta);
                    let _ = pre.smem_last_reads.dom().contains(a);
                };
                assert forall|a: int| sb <= a < sb + (lay.b_bytes as int) implies {
                    &&& (nb ==> !#[trigger] post.smem_last_reads.dom().contains(a))
                    &&& (!nb ==> (epoch == 0 ==> !post.smem_tma_sync.dom().contains(a)
                        && !post.smem_last_reads.dom().contains(a)) && (
                    post.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a].0 == fm
                        && post.smem_tma_sync[a].1 < epoch) && (post.smem_last_reads.dom().contains(
                        a,
                    ) ==> epoch > 0 && forall|r: nat| #[trigger]
                        post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                            && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                            em,
                            (epoch - 1) as nat,
                        )][r as int]))
                } by {
                    reveal(g2s_rem0_smem_meta);
                    let _ = pre.smem_last_reads.dom().contains(a);
                };
            }
        },
        _ => {},
    }
}

/// Preserve `wg_slot_clause` for one untouched slot `s0 != s.si` (zero `forall|s0|` quantifiers!).
proof fn lemma_tma_service_slot_other(ctx: WgCtx, plan: WgPlan, s: G2sStep, s0: nat)
    requires
        s.g.bar_done && s.si < plan.layout.stages as nat && s0 < plan.layout.stages as nat && s0
            != s.si,
        s.g.slots.len() == plan.layout.stages as nat,
        g2s_slots_step(s.pre, s.post, s.idx),
        g2s_tiles_preserved(ctx, plan, s.pre, s.post, s.idx),
        g2s_other_disjoint(ctx, plan, s.si, s0),
        wg_slot_clause(ctx, plan, s.pre, s.g, s0),
        s.pre.barriers.dom().contains(plan.layout.full_bar_addr(&ctx.l, ctx.place(), s0)),
        s.pre.barriers.dom().contains(plan.layout.empty_bar_addr(&ctx.l, ctx.place(), s0)),
        ({
            let lay = plan.layout;
            let ld = s.pre.pending_loads[s.idx];
            &&& ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), s.si)
            &&& ((ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), s.si) && ld.total_bytes
                == lay.a_bytes as nat) || (ld.smem_addr == lay.slot_b_addr(
                &ctx.l,
                ctx.place(),
                s.si,
            ) && ld.total_bytes == lay.b_bytes as nat))
            &&& s.g2.slots.len() == lay.stages as nat && s.g2.slots[s0 as int]
                == s.g.slots[s0 as int]
            &&& s.g2.prod_iter == s.g.prod_iter && s.g2.cons_iter == s.g.cons_iter
        }),
    ensures
        wg_slot_clause(ctx, plan, s.post, s.g2, s0),
{
    hide(slot_laps_done);
    hide(wg_prod_issued_k);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    reveal(wg_slot_clause);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let cth = lay.cons_threads();
    let (pre, post, g, g2, idx) = (s.pre, s.post, s.g, s.g2, s.idx);
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), s0);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), s0);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), s0);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), s0);
    let rem_zero = post.pending_loads.len() < pre.pending_loads.len();
    assert(wg_prod_issued_k(pcs, g2, post, 0) == wg_prod_issued_k(pcs, g, pre, 0)) by {
        reveal(wg_prod_issued_k);
    };
    assert forall|ct: int| 0 <= ct < cth implies wg_cons_done_k(pcs, g2, post, ct)
        == wg_cons_done_k(pcs, g, pre, ct) by {
        reveal(wg_cons_done_k);
    };
    assert(post.barriers[fm] == pre.barriers[fm] && post.barriers[em] == pre.barriers[em]);
    assert forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
        lay.b_bytes as int)) implies !#[trigger] post.smem_last_write.dom().contains(a)
        && !post.smem_unpublished_generic.dom().contains(a) by {
        reveal(g2s_rem0_smem_meta);
        let _ = pre.smem_last_write.dom().contains(a);
    };
    assert forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
        lay.b_bytes as int)) implies #[trigger] post.smem_last_reads.dom().contains(a)
        == pre.smem_last_reads.dom().contains(a) && (pre.smem_last_reads.dom().contains(a)
        ==> post.smem_last_reads[a] == pre.smem_last_reads[a]) by {
        reveal(g2s_rem0_smem_meta);
        let _ = pre.smem_last_reads.dom().contains(a);
    };
    assert forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
        lay.b_bytes as int)) implies #[trigger] post.smem_tma_sync.dom().contains(a)
        == pre.smem_tma_sync.dom().contains(a) && (pre.smem_tma_sync.dom().contains(a)
        ==> post.smem_tma_sync[a] == pre.smem_tma_sync[a]) by {
        reveal(g2s_rem0_smem_meta);
        let _ = pre.smem_tma_sync.dom().contains(a);
    };
    match g.slots[s0 as int] {
        SlotPhase::Empty { .. } => {},
        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
            let k = epoch * stgs + s0;
            assert(k % stgs == s0) by {
                assert(k as int == (stgs as int) * (epoch as int) + (s0 as int))
                    by (nonlinear_arith)
                    requires
                        k == epoch * stgs + s0,
                ;
                vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(
                    epoch as int,
                    s0 as int,
                    stgs as int,
                );
                vstd::arithmetic::div_mod::lemma_small_mod(s0, stgs);
            };
            if a_issued && !a_done {
                let oia0 = choose|ia: int|
                    0 <= ia < pre.pending_loads.len() && (
                    #[trigger] pre.pending_loads[ia]).smem_addr == sa;
                let nia = if !rem_zero || oia0 < idx {
                    oia0
                } else {
                    oia0 - 1
                };
                assert(post.pending_loads[nia].smem_addr == sa);
            }
            if b_issued && !b_done {
                let oib0 = choose|ib: int|
                    0 <= ib < pre.pending_loads.len() && (
                    #[trigger] pre.pending_loads[ib]).smem_addr == sb;
                let nib = if !rem_zero || oib0 < idx {
                    oib0
                } else {
                    oib0 - 1
                };
                assert(post.pending_loads[nib].smem_addr == sb);
            }
            if !tx_funded && (!a_issued || a_done) && (!b_issued || b_done) {
                let _ = (pre.pending_loads[0], pre.pending_loads[0]);
            }
            assert forall|ia: int|
                0 <= ia < post.pending_loads.len() && (#[trigger] post.pending_loads[ia]).smem_addr
                    == sa && a_issued && !a_done && (!b_issued || b_done) implies {
                let ra = post.pending_loads[ia].remaining_bytes as int;
                let rb: int = if !b_issued {
                    lay.b_bytes as int
                } else {
                    0
                };
                if !tx_funded {
                    post.barriers[fm].observed && post.barriers[fm].pending == 1
                        && post.barriers[fm].debt == -(((lay.a_bytes as int) - ra) + ((
                    lay.b_bytes as int) - rb))
                } else {
                    post.barriers[fm].pending == 0 && post.barriers[fm].debt == ra
                        && post.barriers[fm].debt > 0
                }
            } by {
                let oia = if !rem_zero || ia < idx {
                    ia
                } else {
                    ia + 1
                };
                let _ = (pre.pending_loads[oia], pre.pending_loads[0]);
            };
            assert forall|ib: int|
                0 <= ib < post.pending_loads.len() && (#[trigger] post.pending_loads[ib]).smem_addr
                    == sb && (!a_issued || a_done) && b_issued && !b_done implies {
                let ra: int = if !a_issued {
                    lay.a_bytes as int
                } else {
                    0
                };
                let rb = post.pending_loads[ib].remaining_bytes as int;
                if !tx_funded {
                    post.barriers[fm].observed && post.barriers[fm].pending == 1
                        && post.barriers[fm].debt == -(((lay.a_bytes as int) - ra) + ((
                    lay.b_bytes as int) - rb))
                } else {
                    post.barriers[fm].pending == 0 && post.barriers[fm].debt == rb
                        && post.barriers[fm].debt > 0
                }
            } by {
                let oib = if !rem_zero || ib < idx {
                    ib
                } else {
                    ib + 1
                };
                let _ = (pre.pending_loads[0], pre.pending_loads[oib]);
            };
            assert forall|ia: int, ib: int|
                #![trigger post.pending_loads[ia], post.pending_loads[ib]]
                ((a_issued && !a_done) ==> (0 <= ia < post.pending_loads.len()
                    && post.pending_loads[ia].smem_addr == sa)) && ((b_issued && !b_done) ==> (0
                    <= ib < post.pending_loads.len() && post.pending_loads[ib].smem_addr
                    == sb)) implies {
                let rem_a: nat = if !a_issued {
                    lay.a_bytes as nat
                } else if a_done {
                    0nat
                } else {
                    post.pending_loads[ia].remaining_bytes
                };
                let rem_b: nat = if !b_issued {
                    lay.b_bytes as nat
                } else if b_done {
                    0nat
                } else {
                    post.pending_loads[ib].remaining_bytes
                };
                if !tx_funded {
                    post.barriers[fm].observed && post.barriers[fm].pending == 1
                        && post.barriers[fm].debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((
                    lay.b_bytes as int) - (rem_b as int)))
                } else {
                    post.barriers[fm].pending == 0 && post.barriers[fm].debt == (rem_a as int) + (
                    rem_b as int) && post.barriers[fm].debt > 0
                }
            } by {
                let oia = if a_issued && !a_done {
                    if !rem_zero || ia < idx {
                        ia
                    } else {
                        ia + 1
                    }
                } else {
                    0int
                };
                let oib = if b_issued && !b_done {
                    if !rem_zero || ib < idx {
                        ib
                    } else {
                        ib + 1
                    }
                } else {
                    0int
                };
                let _ = (pre.pending_loads[oia], pre.pending_loads[oib]);
            };
            assert forall|a: int|
                sa <= a < sa + (lay.a_bytes as int) && #[trigger] post.smem_tma_sync.dom().contains(
                    a,
                ) && !a_done implies (epoch > 0 && post.smem_tma_sync[a].0 == fm
                && post.smem_tma_sync[a].1 < epoch) by {
                let _ = pre.smem_last_reads.dom().contains(a);
            };
            assert forall|a: int|
                sb <= a < sb + (lay.b_bytes as int) && #[trigger] post.smem_tma_sync.dom().contains(
                    a,
                ) && !b_done implies (epoch > 0 && post.smem_tma_sync[a].0 == fm
                && post.smem_tma_sync[a].1 < epoch) by {
                let _ = pre.smem_last_reads.dom().contains(a);
            };
            assert forall|a: int|
                sa <= a < sa + (
                lay.a_bytes as int) implies #[trigger] post.smem_last_reads.dom().contains(a)
                == pre.smem_last_reads.dom().contains(a) by {
                let _ = post.smem_last_write.dom().contains(a);
            };
            assert forall|a: int|
                sb <= a < sb + (
                lay.b_bytes as int) implies #[trigger] post.smem_last_reads.dom().contains(a)
                == pre.smem_last_reads.dom().contains(a) by {
                let _ = post.smem_last_write.dom().contains(a);
            };
            let _ = em;
        },
        SlotPhase::Readable { epoch, arrived } => {
            let k = epoch * stgs + s0;
            assert(k % stgs == s0) by {
                assert(k as int == (stgs as int) * (epoch as int) + (s0 as int))
                    by (nonlinear_arith)
                    requires
                        k == epoch * stgs + s0,
                ;
                vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(
                    epoch as int,
                    s0 as int,
                    stgs as int,
                );
                vstd::arithmetic::div_mod::lemma_small_mod(s0, stgs);
            };
            assert forall|ct: int| 0 <= ct < cth implies {
                let _ = #[trigger] arrived[ct];
                wg_cons_done_k(pcs, g2, post, ct) == wg_cons_done_k(pcs, g, pre, ct)
            } by {};
            assert forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                    && #[trigger] post.smem_last_reads.dom().contains(
                    a,
                ) implies pre.smem_last_reads.dom().contains(a) && post.smem_last_reads[a]
                == pre.smem_last_reads[a] by {};
        },
    }
}

/// Preserve `wg_slots_inv` across one `cta_step_tma_service` transition by delegating
/// to `lemma_tma_service_pending_loads`, `lemma_tma_service_slot_self`, and
/// `lemma_tma_service_slot_other` (NEVER reveals `wg_slots_inv`!).
pub proof fn lemma_tma_service_slots(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (WgGhost, nat))
    requires
        g.bar_done && plan.layout.cons_threads() > 0,
        wg_slots_inv(ctx, plan, pre, g),
        g2s_slots_step(pre, post, idx),
        g2s_tiles_preserved(ctx, plan, pre, post, idx),
        forall|si: nat|
            si < plan.layout.stages as nat ==> #[trigger] g2s_self_disjoint(ctx, plan, si),
        forall|si: nat, s0: nat|
            si < plan.layout.stages as nat && s0 < plan.layout.stages as nat && s0 != si
                ==> #[trigger] g2s_other_disjoint(ctx, plan, si, s0),
        forall|si: nat|
            si < plan.layout.stages as nat ==> pre.barriers.dom().contains(
                #[trigger] plan.layout.full_bar_addr(&ctx.l, ctx.place(), si),
            ) && pre.barriers.dom().contains(plan.layout.empty_bar_addr(&ctx.l, ctx.place(), si)),
    ensures
        ({
            let (g2, si) = res;
            let lay = plan.layout;
            let ld = pre.pending_loads[idx];
            let is_a = ld.smem_addr == lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let rem_zero = post.pending_loads.len() < pre.pending_loads.len();
            &&& 0 <= idx < pre.pending_loads.len() && si < lay.stages as nat
            &&& ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
            &&& g2 == (WgGhost {
                slots: g.slots.update(
                    si as int,
                    g2s_next_slot(g.slots[si as int], lay.cons_threads(), is_a, rem_zero),
                ),
                ..g
            })
            &&& wg_slots_inv(ctx, plan, post, g2)
        }),
{
    lemma_project_pending_loads_inv(ctx, plan, pre, g);
    let (si, is_a, rem_zero) = lemma_tma_service_pending_loads(ctx, plan, pre, post, g, idx);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    assert(g.slots.len() == stgs);
    let g2 = WgGhost {
        slots: g.slots.update(
            si as int,
            g2s_next_slot(g.slots[si as int], lay.cons_threads(), is_a, rem_zero),
        ),
        ..g
    };
    let s = G2sStep { pre, post, g, g2, idx, si };
    assert(g2s_self_disjoint(ctx, plan, si));
    assert({
        let ld = pre.pending_loads[idx];
        &&& (if is_a {
            ld.total_bytes == lay.a_bytes as nat
        } else {
            ld.total_bytes == lay.b_bytes as nat
        })
        &&& match g.slots[si as int] {
            SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                ld.generation == epoch && if is_a {
                    a_issued && !a_done
                } else {
                    b_issued && !b_done
                }
            },
            _ => false,
        }
    }) by {
        let ld = pre.pending_loads[idx];
        let s1 = choose|s1: nat|
            #![trigger g.slots[s1 as int]]
            s1 < stgs && match g.slots[s1 as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                    &&& ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), s1)
                    &&& ld.generation == epoch
                    &&& ((a_issued && !a_done && ld.smem_addr == lay.slot_a_addr(
                        &ctx.l,
                        ctx.place(),
                        s1,
                    ) && ld.total_bytes == lay.a_bytes as nat) || (b_issued && !b_done
                        && ld.smem_addr == lay.slot_b_addr(&ctx.l, ctx.place(), s1)
                        && ld.total_bytes == lay.b_bytes as nat))
                },
                _ => false,
            };
        if s1 != si {
            assert(g2s_other_disjoint(ctx, plan, si, s1));
        }
    };
    assert forall|s0: nat| s0 < stgs implies #[trigger] wg_slot_clause(ctx, plan, post, g2, s0) by {
        lemma_project_slot_clause(ctx, plan, pre, g, s0);
        if s0 == si {
            assert(forall|i: int, j: int|
                0 <= i < j < pre.pending_loads.len() ==> pre.pending_loads[i].smem_addr
                    != pre.pending_loads[j].smem_addr);
            assert forall|i: int| 0 <= i < pre.pending_loads.len() implies (
            #[trigger] pre.pending_loads[i]).remaining_bytes > 0 by {
                let _ = pre.pending_loads[i];
            };
            lemma_tma_service_slot_self(ctx, plan, s);
        } else {
            assert(g2s_other_disjoint(ctx, plan, si, s0));
            lemma_tma_service_slot_other(ctx, plan, s, s0);
        }
    };
    lemma_assemble_slots_inv(ctx, plan, post, g2);
    (g2, si)
}

} // verus!
