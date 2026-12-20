//! Opaque CTA invariant clauses 1-4 (`wg_prologue_inv`, `wg_reg_inv`, `wg_slots_inv`, `wg_prod_inv`).
use super::plan_geo::*;
use super::slot_inv_base::*;
use super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::concurrency::reg_budget::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::analysis::Cut;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Clause 1: CTA shapes, thread well-formedness, prologue init/fence/BarSync, and barrier visibility.
#[verifier::opaque]
pub open spec fn wg_prologue_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let n = ctx.n_threads();
    let stgs = lay.stages as nat;
    &&& cta_state_shapes(st, n)
    &&& cta_threads_well_formed(st)
    &&& (forall|t: int|
        0 <= t < n ==> {
            let th = #[trigger] st.threads[t];
            &&& th.pc < ctx.lines().len()
            &&& th.r.len() == ctx.p.reg_r_count as nat && th.rd.len() == ctx.p.reg_rd_count as nat
            &&& th.f.len() == ctx.p.reg_f_count as nat && th.h.len() == ctx.p.reg_h_count as nat
            &&& th.p.len() == ctx.p.reg_p_count as nat
            &&& ((!g.bar_done || t < 128) ==> th.mem == ctx.mem)
            &&& st.bar_epoch[t] == if g.bar_done {
                1nat
            } else {
                0nat
            }
            &&& st.block_branch_history[t] == Seq::<(nat, bool)>::empty()
        })
    &&& (forall|k: (int, nat)| #[trigger]
        st.barrier_phase_vclock.dom().contains(k) ==> st.barrier_phase_vclock[k].len() == n)
    &&& if !g.bar_done {
        &&& (forall|t: int|
            0 <= t < n ==> {
                let th = #[trigger] st.threads[t];
                &&& (t == 0 ==> th.pc <= pcs.bar_sync_pc)
                &&& (t > 0 ==> th.pc <= pcs.init_bra_pc || th.pc == pcs.init_join_pc || th.pc
                    == pcs.bar_sync_pc)
                &&& plan.sym_at@[th.pc as int].matches_thread(wg_eval_env(ctx, plan, t, 0), th)
                &&& st.warp_branch_history[t] == Seq::<(nat, bool)>::empty()
                &&& st.wg_branch_history[t] == Seq::<(nat, bool)>::empty()
                &&& st.consumer_cursor[t] == Map::<int, nat>::empty()
                &&& st.tma_acquired[t] == Map::<int, nat>::empty()
            })
        &&& (forall|k: int|
            0 <= k < pcs.init_sites@.len() ==> {
                let site = #[trigger] pcs.init_sites@[k];
                let mb = if site.is_full {
                    lay.full_bar_addr(&ctx.l, ctx.place(), site.stage as nat)
                } else {
                    lay.empty_bar_addr(&ctx.l, ctx.place(), site.stage as nat)
                };
                let exp = if site.is_full {
                    1nat
                } else {
                    lay.cons_threads()
                };
                if st.threads[0].pc > site.pc {
                    &&& st.barriers.get(mb) == Some(phase::start(mb, exp))
                    &&& st.barrier_init_owner.get(mb) == Some(0nat)
                    &&& st.barrier_released.get(mb) == Some(st.threads[0].pc > pcs.init_fence_pc)
                    &&& (st.threads[0].pc > pcs.init_fence_pc
                        ==> st.barrier_release_clock.dom().contains(mb)
                        && st.barrier_release_clock[mb] <= st.vclock[0][0])
                } else {
                    !st.barriers.dom().contains(mb)
                }
            })
        &&& match plan.epilogue {
            WgEpiloguePlan::GlobalStore { .. } => true,
            WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_bar_init_pc, .. } => {
                let eb = region_base_addr(&ctx.l, ctx.place(), epi_bar_region)->Some_0;
                if st.threads[0].pc > epi_bar_init_pc {
                    &&& st.barriers.get(eb) == Some(phase::start(eb, lay.cons_threads()))
                    &&& st.barrier_init_owner.get(eb) == Some(0nat)
                    &&& st.barrier_released.get(eb) == Some(st.threads[0].pc > pcs.init_fence_pc)
                    &&& (st.threads[0].pc > pcs.init_fence_pc
                        ==> st.barrier_release_clock.dom().contains(eb)
                        && st.barrier_release_clock[eb] <= st.vclock[0][0])
                } else {
                    !st.barriers.dom().contains(eb)
                }
            },
        }
        &&& (forall|addr: int| #[trigger]
            st.barriers.dom().contains(addr) ==> ((exists|si: nat|
                #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), si)]
                #![trigger lay.empty_bar_addr(&ctx.l, ctx.place(), si)]
                si < stgs && (addr == lay.full_bar_addr(&ctx.l, ctx.place(), si) || addr
                    == lay.empty_bar_addr(&ctx.l, ctx.place(), si))) || match plan.epilogue {
                WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } => addr == region_base_addr(
                    &ctx.l,
                    ctx.place(),
                    epi_bar_region,
                )->Some_0,
                WgEpiloguePlan::GlobalStore { .. } => false,
            }))
        &&& st.pending_loads.len() == 0 && st.pending_stores.len() == 0 && st.pending_wgmmas.len()
            == 0
        &&& st.smem == Map::<int, int>::empty() && st.smem_ideal == Map::<
            int,
            (Storage, Cut),
        >::empty()
        &&& st.smem_last_write == Map::<int, (nat, nat)>::empty() && st.smem_last_reads == Map::<
            int,
            Map<nat, nat>,
        >::empty()
        &&& st.smem_tma_sync == Map::<int, (int, nat)>::empty() && st.smem_unpublished_generic
            == Map::<int, nat>::empty()
        &&& st.barrier_phase_vclock == Map::<(int, nat), Seq<nat>>::empty()
        &&& st.barrier_phase_tma == Map::<(int, nat), Map<int, nat>>::empty()
        &&& st.next_bulk_group == Map::<nat, nat>::empty()
    } else {
        &&& (forall|t: int| 0 <= t < n ==> (#[trigger] st.threads[t]).pc > pcs.bar_sync_pc)
        &&& (forall|addr: int| #[trigger]
            st.barriers.dom().contains(addr) <==> ((exists|si: nat|
                #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), si)]
                #![trigger lay.empty_bar_addr(&ctx.l, ctx.place(), si)]
                si < stgs && (addr == lay.full_bar_addr(&ctx.l, ctx.place(), si) || addr
                    == lay.empty_bar_addr(&ctx.l, ctx.place(), si))) || match plan.epilogue {
                WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } => addr == region_base_addr(
                    &ctx.l,
                    ctx.place(),
                    epi_bar_region,
                )->Some_0,
                WgEpiloguePlan::GlobalStore { .. } => false,
            }))
        &&& (forall|t: int, addr: int|
            0 <= t < n && st.barriers.dom().contains(addr) ==> #[trigger] barrier_visible_to(
                st,
                t,
                addr,
            ))
    }
}

/// Clause 2: `wg_reg_cap` exact per-warpgroup accounting, CTA register conservation, and `spec_wgmma_reg_cap_ok`.
#[verifier::opaque]
pub open spec fn wg_reg_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    &&& g.wg_reg_done.len() == lay.n_wgs()
    &&& (!g.bar_done ==> forall|wg: int| 0 <= wg < lay.n_wgs() ==> !g.wg_reg_done[wg])
    &&& (forall|wg: nat| #[trigger]
        st.wg_reg_cap.dom().contains(wg) <==> (wg < lay.n_wgs() && g.wg_reg_done[wg as int]))
    &&& (g.wg_reg_done[0] ==> st.wg_reg_cap[0nat] == lay.prod_regs as nat)
    &&& (forall|wg: nat|
        1 <= wg < lay.n_wgs() && g.wg_reg_done[wg as int] ==> {
            &&& (#[trigger] st.wg_reg_cap[wg]) == lay.cons_regs as nat
            &&& spec_wgmma_reg_cap_ok(&ctx.l, ctx.lines(), st.wg_reg_cap, wg, lay.tile_n as int)
        })
    &&& spec_cta_wg_reg_sum(st.wg_reg_cap, lay.n_wgs(), lay.base_regs as nat)
        <= spec_cta_reg_budget(ctx.l.target_arch)
}

/// Clause 3: Per-slot ownership, `full`/`empty` barriers, `pending_loads`, slot SMEM, and producer/consumer lap coupling.
#[verifier::opaque]
pub open spec fn wg_slots_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let cth = lay.cons_threads();
    let n = ctx.n_threads();
    &&& g.slots.len() == stgs
    &&& if !g.bar_done {
        forall|si: int| 0 <= si < stgs ==> g.slots[si] == (SlotPhase::Empty { epoch: 0nat })
    } else {
        &&& (forall|i: int, j: int|
            0 <= i < j < st.pending_loads.len() ==> st.pending_loads[i].smem_addr
                != st.pending_loads[j].smem_addr)
        &&& (forall|i: int|
            0 <= i < st.pending_loads.len() ==> {
                let ld = #[trigger] st.pending_loads[i];
                exists|si: nat|
                    #![trigger g.slots[si as int]]
                    si < stgs && match g.slots[si as int] {
                        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                            let k = epoch * stgs + si;
                            &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(
                                &ctx.l,
                                ctx.place(),
                                si,
                            )
                            &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
                            &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                                == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                                == lay.a_bytes as nat && ld.coords == seq![
                                (k as int) * (lay.tile_k as int),
                                (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                            ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                                == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                                == lay.b_bytes as nat && ld.coords == seq![
                                (k as int) * (lay.tile_k as int),
                                (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                            ]))
                        },
                        _ => false,
                    }
            })
        &&& (forall|si: nat|
            si < stgs ==> {
                let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
                let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
                let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
                let fb = st.barriers[fm];
                let eb = st.barriers[em];
                &&& fb.address == fm && fb.expected == 1
                &&& eb.address == em && eb.expected == cth && eb.debt == 0
                &&& (forall|ep: nat|
                    #![trigger st.barrier_phase_vclock.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep))]
                    #![trigger st.barrier_phase_tma.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep))]
                    ep < eb.generation ==> {
                        let key = (em, ep);
                        &&& st.barrier_phase_vclock.dom().contains(key)
                        &&& st.barrier_phase_vclock[key].len() == n
                        &&& st.barrier_phase_tma.dom().contains(key)
                        &&& tma_has_acquired(st.barrier_phase_tma[key], fm, ep)
                    })
                &&& (forall|a: int|
                    (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                        ==> !#[trigger] st.smem_last_write.dom().contains(a)
                        && !st.smem_unpublished_generic.dom().contains(a))
                &&& match g.slots[si as int] {
                    SlotPhase::Empty { epoch } => {
                        &&& fb.generation == epoch && fb.pending == 1 && fb.debt == 0 && fb.observed
                        &&& eb.generation == epoch && eb.pending == cth && (epoch == 0
                            ==> eb.observed)
                        &&& slot_laps_done(wg_prod_issued_k(pcs, g, st, 0), stgs, si) == epoch
                        &&& (forall|ct: int|
                            0 <= ct < cth ==> slot_laps_done(
                                wg_cons_done_k(pcs, g, st, ct),
                                stgs,
                                si,
                            ) == epoch)
                        &&& (forall|a: int|
                            (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
                            lay.b_bytes as int)) ==> {
                                &&& (epoch == 0 ==> !#[trigger] st.smem_tma_sync.dom().contains(a)
                                    && !st.smem_last_reads.dom().contains(a))
                                &&& (st.smem_tma_sync.dom().contains(a) ==> st.smem_tma_sync[a].0
                                    == fm && st.smem_tma_sync[a].1 < epoch)
                                &&& (st.smem_last_reads.dom().contains(a) ==> epoch > 0 && forall|
                                    r: nat,
                                | #[trigger]
                                    st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
                                        && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                                        em,
                                        (epoch - 1) as nat,
                                    )][r as int])
                            })
                    },
                    SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
                        let k = epoch * stgs + si;
                        &&& a_issued && (a_done ==> a_issued) && (b_done ==> b_issued) && (tx_funded
                            ==> b_issued)
                        &&& !(a_done && b_done && tx_funded)
                        &&& fb.generation == epoch && eb.generation == epoch && eb.pending == cth
                            && eb.observed
                        &&& slot_laps_done(wg_prod_issued_k(pcs, g, st, 0), stgs, si)
                            == if tx_funded {
                            epoch + 1
                        } else {
                            epoch
                        }
                        &&& (!tx_funded ==> g.prod_iter[0] < lay.trips() && si == g.prod_iter[0]
                            % stgs && ((st.threads[0].pc == pcs.prod_tma_b_pc && !b_issued) || (
                        st.threads[0].pc == pcs.prod_tx_pc && b_issued)))
                        &&& (forall|ct: int|
                            0 <= ct < cth ==> slot_laps_done(
                                wg_cons_done_k(pcs, g, st, ct),
                                stgs,
                                si,
                            ) == epoch)
                        &&& (a_done ==> wg_tile_a_loaded(ctx, plan, k, st))
                        &&& (b_done ==> wg_tile_b_loaded(ctx, plan, k, st))
                        &&& (a_issued && !a_done ==> exists|ia: int|
                            0 <= ia < st.pending_loads.len() && (
                            #[trigger] st.pending_loads[ia]).smem_addr == sa)
                        &&& (b_issued && !b_done ==> exists|ib: int|
                            0 <= ib < st.pending_loads.len() && (
                            #[trigger] st.pending_loads[ib]).smem_addr == sb)
                        &&& (forall|ia: int, ib: int|
                            #![trigger st.pending_loads[ia], st.pending_loads[ib]]
                            ((a_issued && !a_done) ==> (0 <= ia < st.pending_loads.len()
                                && st.pending_loads[ia].smem_addr == sa)) && ((b_issued && !b_done)
                                ==> (0 <= ib < st.pending_loads.len()
                                && st.pending_loads[ib].smem_addr == sb)) ==> {
                                let rem_a: nat = if !a_issued {
                                    lay.a_bytes as nat
                                } else if a_done {
                                    0nat
                                } else {
                                    st.pending_loads[ia].remaining_bytes
                                };
                                let rem_b: nat = if !b_issued {
                                    lay.b_bytes as nat
                                } else if b_done {
                                    0nat
                                } else {
                                    st.pending_loads[ib].remaining_bytes
                                };
                                if !tx_funded {
                                    fb.observed && fb.pending == 1 && fb.debt == -(((
                                    lay.a_bytes as int) - (rem_a as int)) + ((lay.b_bytes as int)
                                        - (rem_b as int)))
                                } else {
                                    fb.pending == 0 && fb.debt == (rem_a as int) + (rem_b as int)
                                        && fb.debt > 0
                                }
                            })
                        &&& (forall|a: int|
                            sa <= a < sa + (lay.a_bytes as int) ==> {
                                &&& (a_done ==> !#[trigger] st.smem_last_reads.dom().contains(a))
                                &&& (!a_done ==> (epoch == 0 ==> !st.smem_tma_sync.dom().contains(a)
                                    && !st.smem_last_reads.dom().contains(a)) && (
                                st.smem_tma_sync.dom().contains(a) ==> st.smem_tma_sync[a].0 == fm
                                    && st.smem_tma_sync[a].1 < epoch) && (
                                st.smem_last_reads.dom().contains(a) ==> epoch > 0 && forall|r: nat|
                                 #[trigger]
                                    st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
                                        && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                                        em,
                                        (epoch - 1) as nat,
                                    )][r as int]))
                            })
                        &&& (forall|a: int|
                            sb <= a < sb + (lay.b_bytes as int) ==> {
                                &&& (b_done ==> !#[trigger] st.smem_last_reads.dom().contains(a))
                                &&& (!b_done ==> (epoch == 0 ==> !st.smem_tma_sync.dom().contains(a)
                                    && !st.smem_last_reads.dom().contains(a)) && (
                                st.smem_tma_sync.dom().contains(a) ==> st.smem_tma_sync[a].0 == fm
                                    && st.smem_tma_sync[a].1 < epoch) && (
                                st.smem_last_reads.dom().contains(a) ==> epoch > 0 && forall|r: nat|
                                 #[trigger]
                                    st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
                                        && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                                        em,
                                        (epoch - 1) as nat,
                                    )][r as int]))
                            })
                    },
                    SlotPhase::Readable { epoch, arrived } => {
                        let k = epoch * stgs + si;
                        let rem = wg_count_false(arrived);
                        &&& arrived.len() == cth && rem > 0
                        &&& fb.generation == epoch + 1 && fb.pending == 1 && fb.debt == 0
                        &&& eb.generation == epoch && eb.pending == rem && eb.observed
                        &&& wg_tile_a_loaded(ctx, plan, k, st) && wg_tile_b_loaded(ctx, plan, k, st)
                        &&& slot_laps_done(wg_prod_issued_k(pcs, g, st, 0), stgs, si) == epoch + 1
                        &&& (forall|ct: int|
                            0 <= ct < cth ==> slot_laps_done(
                                wg_cons_done_k(pcs, g, st, ct),
                                stgs,
                                si,
                            ) == if arrived[ct] {
                                epoch + 1
                            } else {
                                epoch
                            })
                        &&& (rem < cth ==> st.barrier_phase_vclock.dom().contains((em, epoch))
                            && st.barrier_phase_tma.dom().contains((em, epoch)) && tma_has_acquired(
                            st.barrier_phase_tma[(em, epoch)],
                            fm,
                            epoch,
                        ))
                        &&& (forall|a: int|
                            (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
                            lay.b_bytes as int)) && #[trigger] st.smem_last_reads.dom().contains(a)
                                ==> forall|r: nat| #[trigger]
                                st.smem_last_reads[a].dom().contains(r) ==> 128 <= (r as int) < n
                                    && if arrived[(r as int) - 128] {
                                    st.barrier_phase_vclock.dom().contains((em, epoch))
                                        && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                                        em,
                                        epoch,
                                    )][r as int]
                                } else {
                                    st.smem_last_reads[a][r] <= st.vclock[r as int][r as int]
                                })
                    },
                }
            })
    }
}

/// Clause 4: Producer WG 0 (`t in 0..128`) PC range, symbolic registers, leader-only ring loop, and slot coupling.
#[verifier::opaque]
pub open spec fn wg_prod_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let lines = ctx.lines();
    &&& g.prod_iter.len() == 128
    &&& !st.wgmma_seen_fence[0]
    &&& (forall|pi: int|
        0 <= pi < st.pending_wgmmas.len() ==> (#[trigger] st.pending_wgmmas[pi]).warpgroup != 0)
    &&& if !g.bar_done {
        forall|t: int| 0 <= t < 128 ==> g.prod_iter[t] == 0
    } else {
        forall|t: int|
            0 <= t < 128 ==> {
                let th = #[trigger] st.threads[t];
                let k = g.prod_iter[t];
                let waited = wg_passed_wait(
                    lines,
                    pcs.prod_wait_pc,
                    pcs.prod_wait_bra_pc,
                    pcs.prod_back_bra_pc,
                    th,
                );
                &&& (!g.wg_reg_done[0] <==> th.pc <= pcs.prod_dec_pc)
                &&& st.warp_branch_history[t] == wg_branch_hist_for(
                    lines,
                    plan,
                    t,
                    th.pc,
                    k,
                    CollectiveScope::Warp,
                )
                &&& st.wg_branch_history[t] == wg_branch_hist_for(
                    lines,
                    plan,
                    t,
                    th.pc,
                    k,
                    CollectiveScope::Warpgroup,
                )
                &&& if t > 0 {
                    &&& k == 0
                    &&& (pcs.bar_sync_pc < th.pc <= pcs.prod_leader_bra_pc || th.pc
                        == pcs.prod_skip_label_pc || th.pc == pcs.prod_done_bra_pc || th.pc
                        == pcs.done_label_pc || th.pc == pcs.ret_pc)
                    &&& (th.pc <= pcs.prod_leader_bra_pc
                        ==> plan.sym_at@[th.pc as int].matches_thread(
                        wg_eval_env(ctx, plan, t, 0),
                        th,
                    ))
                    &&& st.consumer_cursor[t] == Map::<int, nat>::empty()
                } else {
                    &&& k <= lay.trips()
                    &&& (pcs.bar_sync_pc < th.pc <= pcs.prod_done_bra_pc || th.pc
                        == pcs.done_label_pc || th.pc == pcs.ret_pc)
                    &&& (th.pc < pcs.prod_hdr_pc ==> k == 0)
                    &&& (th.pc >= pcs.prod_exit_label_pc ==> k == lay.trips())
                    &&& (pcs.prod_cond_bra_pc < th.pc <= pcs.prod_back_bra_pc ==> k < lay.trips())
                    &&& (th.pc < pcs.prod_exit_label_pc
                        ==> plan.sym_at@[th.pc as int].matches_thread(
                        wg_eval_env(ctx, plan, 0, k),
                        th,
                    ))
                    &&& (th.pc == pcs.prod_wait_bra_pc ==> {
                        let wp = wg_wait_pred(lines, pcs.prod_wait_pc);
                        (wp.id as int) < th.p.len() && th.p[wp.id as int] is Some
                    })
                    &&& (forall|si: nat|
                        si < stgs ==> {
                            let em = #[trigger] lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                            let laps = slot_laps_done(k, stgs, si);
                            wg_cursor_val(st.consumer_cursor[0], em) == if k < lay.trips() && si
                                == k % stgs {
                                if laps == 0 {
                                    0nat
                                } else if waited {
                                    laps
                                } else {
                                    (laps - 1) as nat
                                }
                            } else {
                                if laps == 0 {
                                    0nat
                                } else {
                                    (laps - 1) as nat
                                }
                            }
                        })
                    &&& (k < lay.trips() && waited ==> {
                        let si = k % stgs;
                        let ep = k / stgs;
                        let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
                        let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
                        &&& st.barriers[em].generation >= ep
                        &&& (th.pc <= pcs.prod_tma_a_pc ==> st.barriers[em].observed)
                        &&& (ep > 0 ==> tma_has_acquired(st.tma_acquired[0], fm, (ep - 1) as nat)
                            && (forall|u: int|
                            0 <= u < ctx.n_threads() ==> st.vclock[0][u]
                                >= st.barrier_phase_vclock[(em, (ep - 1) as nat)][u]))
                        &&& (th.pc <= pcs.prod_tma_a_pc ==> g.slots[si as int] == (
                        SlotPhase::Empty { epoch: ep }))
                        &&& (th.pc == pcs.prod_tma_b_pc ==> match g.slots[si as int] {
                            SlotPhase::Filling { epoch, a_issued, b_issued, tx_funded, .. } => epoch
                                == ep && a_issued && !b_issued && !tx_funded,
                            _ => false,
                        })
                        &&& (th.pc == pcs.prod_tx_pc ==> match g.slots[si as int] {
                            SlotPhase::Filling { epoch, a_issued, b_issued, tx_funded, .. } => epoch
                                == ep && a_issued && b_issued && !tx_funded,
                            _ => false,
                        })
                    })
                }
            }
    }
}

} // verus!
