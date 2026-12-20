//! Modular introduction & framing helpers for `wg_cons_inv` (`ZERO` `pre` state
//! in intro; isolated `wg_cons_wg_ok` framing), eliminating multi-quantifier stalls.
use super::super::plan_geo::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::{WgCtx, WgPlan};
pub use super::cons_slot_intro::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Per-thread body of `wg_cons_inv` (`g.bar_done == true`) for consumer thread `ct`.
pub open spec fn wg_cons_thread_ok(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    ct: int,
) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let lines = ctx.lines();
    let t = 128 + ct;
    let cwg = ct / 128;
    let wg = (1 + cwg) as nat;
    let lt = ct % 128;
    let th = st.threads[t];
    let k = g.cons_iter[ct];
    let waited = wg_passed_wait(
        lines,
        pcs.cons_wait_pc,
        pcs.cons_wait_bra_pc,
        pcs.cons_arr_empty_pc,
        th,
    );
    let waited_cur = wg_passed_wait(
        lines,
        pcs.cons_wait_pc,
        pcs.cons_wait_bra_pc,
        pcs.cons_back_bra_pc,
        th,
    );
    &&& k <= lay.trips()
    &&& ((pcs.bar_sync_pc < th.pc <= pcs.split_bra_pc) || (pcs.cons_label_pc <= th.pc
        <= pcs.ret_pc))
    &&& (!g.wg_reg_done[wg as int] <==> th.pc <= pcs.cons_inc_pc)
    &&& (th.pc < pcs.cons_hdr_pc ==> k == 0)
    &&& (th.pc >= pcs.cons_exit_label_pc ==> k == lay.trips())
    &&& (pcs.cons_cond_bra_pc < th.pc <= pcs.cons_back_bra_pc ==> k < lay.trips())
    &&& (th.pc < pcs.done_label_pc ==> plan.sym_at@[th.pc as int].matches_thread(
        wg_eval_env(ctx, plan, t, k),
        th,
    ))
    &&& (th.pc == pcs.cons_wait_bra_pc ==> (wg_wait_pred(lines, pcs.cons_wait_pc).id as int)
        < th.p.len() && th.p[wg_wait_pred(lines, pcs.cons_wait_pc).id as int] is Some)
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
    &&& (forall|si: nat|
        si < stgs ==> {
            let fm = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let laps = slot_laps_done(k, stgs, si);
            wg_cursor_val(st.consumer_cursor[t], fm) == if k < lay.trips() && si == k % stgs
                && waited_cur {
                laps + 1
            } else {
                laps
            }
        })
    &&& (k < lay.trips() && waited ==> {
        let si = k % stgs;
        let ep = k / stgs;
        let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
        &&& st.barriers[fm].observed
        &&& tma_has_acquired(st.tma_acquired[t], fm, ep)
        &&& match g.slots[si as int] {
            SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct],
            _ => false,
        }
    })
    &&& (forall|a: int|
        0 <= a < lay.num_acc() ==> {
            let reg = #[trigger] pcs.cons_acc_regs@[a];
            if th.pc >= pcs.cons_hdr_pc {
                let steps = wg_cons_steps(plan, st, g, ct);
                match wgmma_latest_pending(st.pending_wgmmas, wg as int, reg.id) {
                    Some(pw) => pw.result_words.len() == 128 && pw.result_ideals.len() == 128
                        && pw.result_words[lt].dom().contains(reg.id)
                        && pw.result_ideals[lt].dom().contains(reg.id)
                        && pw.result_words[lt][reg.id] == g.acc_words[ct][a] && wg_acc_word_ok(
                        ctx,
                        plan,
                        ct,
                        a,
                        pw.result_words[lt][reg.id],
                        pw.result_ideals[lt][reg.id],
                        steps,
                    ),
                    None => {
                        let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
                        &&& th.f[reg.id as int] == Some(g.acc_words[ct][a])
                        &&& (steps > 0 ==> st.ideal_regs[t].dom().contains(reg.id))
                        &&& ideal_reg(th, iv, reg) is Some
                        &&& wg_acc_word_ok(
                            ctx,
                            plan,
                            ct,
                            a,
                            g.acc_words[ct][a],
                            ideal_reg(th, iv, reg)->Some_0,
                            steps,
                        )
                    },
                }
            } else {
                forall|zpc: int|
                    (pcs.cons_inc_pc as int) < zpc < (th.pc as int) && #[trigger] lines[zpc] == (
                    FlatPtxLine::Inst {
                        inst: KernelInst::MovF32 {
                            dst_f: reg,
                            src_f32: F32Operand::Bits { bits: 0 },
                        },
                    }) ==> th.f[reg.id as int] == Some(0) && !st.ideal_regs[t].dom().contains(
                        reg.id,
                    )
            }
        })
}

/// Named predicate for `pending_wgmmas.filter(...)` so `wg_cons_wg_ok` and callers share one closure.
pub open spec fn wg_is_wg(wg: nat) -> spec_fn(PendingWgmma) -> bool {
    |pw: PendingWgmma| pw.warpgroup == wg
}

/// Per-warpgroup body of `wg_cons_inv` (`g.bar_done == true`) for consumer WG `cwg`.
pub open spec fn wg_cons_wg_ok(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    cwg: int,
) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let wg = (1 + cwg) as nat;
    let in_block = pcs.cons_wgmma_fence_pc < st.threads[128 * (wg as int)].pc && st.threads[128 * (
    wg as int)].pc <= pcs.cons_wgmma_wait_pc;
    let wg_pws = st.pending_wgmmas.filter(wg_is_wg(wg));
    &&& g.wgmma_k[cwg] <= lay.k_steps as nat
    &&& (g.wgmma_committed[cwg] ==> g.wgmma_k[cwg] == lay.k_steps as nat)
    &&& (forall|lt: int|
        0 <= lt < 128 ==> #[trigger] wg_cons_wgmma_iter(pcs, g, st, 128 * cwg + lt)
            == wg_cons_wgmma_iter(pcs, g, st, 128 * cwg))
    &&& (in_block <==> (exists|lt: int|
        #![trigger st.threads[128 * (1 + cwg) + lt]]
        0 <= lt < 128 && pcs.cons_wgmma_fence_pc < st.threads[128 * (1 + cwg) + lt].pc
            <= pcs.cons_wgmma_wait_pc))
    &&& (in_block ==> {
        let iter0 = g.cons_iter[128 * cwg];
        let si = iter0 % stgs;
        let lo_pc = if g.wgmma_k[cwg] == 0 {
            pcs.cons_wgmma_fence_pc
        } else {
            pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int - 1]
        };
        let hi_pc = if g.wgmma_k[cwg] < lay.k_steps as nat {
            pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int]
        } else if !g.wgmma_committed[cwg] {
            pcs.cons_commit_pc
        } else {
            pcs.cons_wgmma_wait_pc
        };
        &&& st.wgmma_seen_fence[wg as int]
        &&& st.wgmma_unfenced_f[wg as int] == Set::<u32>::empty()
        &&& wg_pws.len() == g.wgmma_k[cwg]
        &&& (g.wgmma_committed[cwg] ==> st.next_wgmma_group[wg as int] > 0)
        &&& (forall|lt: int|
            #![trigger st.threads[128 * (1 + cwg) + lt]]
            #![trigger g.cons_iter[128 * cwg + lt]]
            0 <= lt < 128 ==> {
                let ct = 128 * cwg + lt;
                let th = st.threads[128 * (1 + cwg) + lt];
                &&& g.cons_iter[ct] == iter0
                &&& lo_pc < th.pc <= hi_pc
                &&& (g.wgmma_committed[cwg] <==> th.pc == pcs.cons_wgmma_wait_pc)
            })
        &&& (forall|pi: int|
            #![trigger wg_pws[pi]]
            0 <= pi < wg_pws.len() ==> {
                let pw = wg_pws[pi];
                let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
                let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
                &&& pw.n_dim == lay.tile_n && pw.a_reg_ids == Set::<u32>::empty()
                &&& pw.d_reg_ids == regf32_seq_set(pcs.cons_acc_regs@)
                &&& pw.group_id == if g.wgmma_committed[cwg] {
                    Some((st.next_wgmma_group[wg as int] - 1) as nat)
                } else {
                    None
                }
                &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
                &&& (forall|lt: int|
                    0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == regf32_seq_set(
                        pcs.cons_acc_regs@,
                    ))
                &&& (forall|lt: int|
                    0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == regf32_seq_set(
                        pcs.cons_acc_regs@,
                    ))
                &&& (forall|r: int| #[trigger]
                    pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (lay.a_bytes as int))
                        || (sb <= r && r + 16 <= sb + (lay.b_bytes as int)))
            })
    })
    &&& (!in_block ==> g.wgmma_k[cwg] == 0 && !g.wgmma_committed[cwg] && wg_pws.len() == 0)
}

/// Eliminate `wg_cons_inv` for one consumer warpgroup `cwg` with the shared `wg_is_wg` closure.
pub proof fn lemma_wg_cons_wg_elim(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, cwg: int)
    requires
        wg_cons_inv(ctx, plan, st, g),
        g.bar_done,
        0 <= cwg < plan.layout.cons_wgs as int,
    ensures
        wg_cons_wg_ok(ctx, plan, st, g, cwg),
{
    reveal(wg_cons_inv);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let wg = (1 + cwg) as nat;
    assert(g.wgmma_k[cwg] <= lay.k_steps as nat);
    assert forall|f: spec_fn(PendingWgmma) -> bool|
        (forall|pw: PendingWgmma| #[trigger] f(pw) == (pw.warpgroup == wg)) implies (
    #[trigger] st.pending_wgmmas.filter(f)) == st.pending_wgmmas.filter(wg_is_wg(wg)) by {
        assert(f =~= wg_is_wg(wg));
    }
    let in_block = pcs.cons_wgmma_fence_pc < st.threads[128 * (wg as int)].pc && st.threads[128 * (
    wg as int)].pc <= pcs.cons_wgmma_wait_pc;
    let wg_pws = st.pending_wgmmas.filter(wg_is_wg(wg));
    assert(in_block <==> (exists|lt: int|
        #![trigger st.threads[128 * (1 + cwg) + lt]]
        0 <= lt < 128 && pcs.cons_wgmma_fence_pc < st.threads[128 * (1 + cwg) + lt].pc
            <= pcs.cons_wgmma_wait_pc));
    if in_block {
        let iter0 = g.cons_iter[128 * cwg];
        let si = iter0 % (lay.stages as nat);
        assert(st.wgmma_seen_fence[wg as int] && st.wgmma_unfenced_f[wg as int] == Set::<
            u32,
        >::empty() && wg_pws.len() == g.wgmma_k[cwg]);
        assert forall|lt: int|
            #![trigger st.threads[128 * (1 + cwg) + lt]]
            #![trigger g.cons_iter[128 * cwg + lt]]
            0 <= lt < 128 implies {
            let ct = 128 * cwg + lt;
            let th = st.threads[128 * (1 + cwg) + lt];
            let lo_pc = if g.wgmma_k[cwg] == 0 {
                pcs.cons_wgmma_fence_pc
            } else {
                pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int - 1]
            };
            let hi_pc = if g.wgmma_k[cwg] < lay.k_steps as nat {
                pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int]
            } else if !g.wgmma_committed[cwg] {
                pcs.cons_commit_pc
            } else {
                pcs.cons_wgmma_wait_pc
            };
            &&& g.cons_iter[ct] == iter0
            &&& lo_pc < th.pc <= hi_pc
            &&& (g.wgmma_committed[cwg] <==> th.pc == pcs.cons_wgmma_wait_pc)
        } by {
            let _ = st.threads[128 * (1 + cwg) + lt];
        }
        assert forall|pi: int| #![trigger wg_pws[pi]] 0 <= pi < wg_pws.len() implies {
            let pw = wg_pws[pi];
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            &&& pw.n_dim == lay.tile_n && pw.a_reg_ids == Set::<u32>::empty()
            &&& pw.d_reg_ids == regf32_seq_set(pcs.cons_acc_regs@)
            &&& pw.group_id == if g.wgmma_committed[cwg] {
                Some((st.next_wgmma_group[wg as int] - 1) as nat)
            } else {
                None
            }
            &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == regf32_seq_set(
                    pcs.cons_acc_regs@,
                ))
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] pw.result_ideals[lt]).dom() == regf32_seq_set(
                    pcs.cons_acc_regs@,
                ))
            &&& (forall|r: int| #[trigger]
                pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (lay.a_bytes as int)) || (sb
                    <= r && r + 16 <= sb + (lay.b_bytes as int)))
        } by {
            let pw = wg_pws[pi];
            assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] pw.result_ideals[lt]).dom()
                == regf32_seq_set(pcs.cons_acc_regs@) by {
                assert(pw.result_words[lt].dom() == regf32_seq_set(pcs.cons_acc_regs@));
            }
        }
    } else {
        assert(g.wgmma_k[cwg] == 0 && !g.wgmma_committed[cwg] && wg_pws.len() == 0);
    }
}

/// Pure introduction of `wg_cons_inv` (`g.bar_done == true`) from its 3 modular pieces.
pub proof fn lemma_wg_cons_inv_intro(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        g.bar_done,
        g.cons_iter.len() == plan.layout.cons_threads(),
        g.wgmma_k.len() == plan.layout.cons_wgs as nat,
        g.wgmma_committed.len() == plan.layout.cons_wgs as nat,
        g.acc_words.len() == plan.layout.cons_threads(),
        forall|ct: int|
            0 <= ct < plan.layout.cons_threads() ==> (#[trigger] g.acc_words[ct]).len()
                == plan.layout.num_acc(),
        forall|ct: int|
            #![trigger st.threads[128 + ct]]
            0 <= ct < plan.layout.cons_threads() ==> wg_cons_thread_ok(ctx, plan, st, g, ct),
        forall|pi: int|
            0 <= pi < st.pending_wgmmas.len() ==> 1 <= (#[trigger] st.pending_wgmmas[pi]).warpgroup
                < plan.layout.n_wgs(),
        forall|cwg: int|
            #![trigger g.wgmma_k[cwg]]
            0 <= cwg < plan.layout.cons_wgs as int ==> wg_cons_wg_ok(ctx, plan, st, g, cwg),
    ensures
        wg_cons_inv(ctx, plan, st, g),
{
    reveal(wg_cons_inv);
    assert forall|cwg: int|
        #![trigger g.wgmma_k[cwg]]
        0 <= cwg < plan.layout.cons_wgs as int implies ({
        let lay = plan.layout;
        let pcs = plan.pcs;
        let stgs = lay.stages as nat;
        let wg = (1 + cwg) as nat;
        let in_block = pcs.cons_wgmma_fence_pc < st.threads[128 * (wg as int)].pc && st.threads[128
            * (wg as int)].pc <= pcs.cons_wgmma_wait_pc;
        let wg_pws = st.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg);
        &&& g.wgmma_k[cwg] <= lay.k_steps as nat
        &&& (g.wgmma_committed[cwg] ==> g.wgmma_k[cwg] == lay.k_steps as nat)
        &&& (forall|lt: int|
            0 <= lt < 128 ==> #[trigger] wg_cons_wgmma_iter(pcs, g, st, 128 * cwg + lt)
                == wg_cons_wgmma_iter(pcs, g, st, 128 * cwg))
        &&& (in_block <==> (exists|lt: int|
            #![trigger st.threads[128 * (1 + cwg) + lt]]
            0 <= lt < 128 && pcs.cons_wgmma_fence_pc < st.threads[128 * (1 + cwg) + lt].pc
                <= pcs.cons_wgmma_wait_pc))
        &&& (in_block ==> {
            let iter0 = g.cons_iter[128 * cwg];
            let si = iter0 % stgs;
            let lo_pc = if g.wgmma_k[cwg] == 0 {
                pcs.cons_wgmma_fence_pc
            } else {
                pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int - 1]
            };
            let hi_pc = if g.wgmma_k[cwg] < lay.k_steps as nat {
                pcs.cons_wgmma_pcs@[g.wgmma_k[cwg] as int]
            } else if !g.wgmma_committed[cwg] {
                pcs.cons_commit_pc
            } else {
                pcs.cons_wgmma_wait_pc
            };
            &&& st.wgmma_seen_fence[wg as int] && st.wgmma_unfenced_f[wg as int] == Set::<
                u32,
            >::empty()
            &&& wg_pws.len() == g.wgmma_k[cwg]
            &&& (g.wgmma_committed[cwg] ==> st.next_wgmma_group[wg as int] > 0)
            &&& (forall|lt: int|
                #![trigger st.threads[128 * (1 + cwg) + lt]]
                0 <= lt < 128 ==> {
                    let ct = 128 * cwg + lt;
                    let th = st.threads[128 * (1 + cwg) + lt];
                    &&& g.cons_iter[ct] == iter0 && lo_pc < th.pc <= hi_pc
                    &&& (g.wgmma_committed[cwg] <==> th.pc == pcs.cons_wgmma_wait_pc)
                })
            &&& (forall|pi: int|
                #![trigger wg_pws[pi]]
                0 <= pi < wg_pws.len() ==> {
                    let pw = wg_pws[pi];
                    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
                    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
                    &&& pw.n_dim == lay.tile_n && pw.a_reg_ids == Set::<u32>::empty()
                    &&& pw.d_reg_ids == regf32_seq_set(pcs.cons_acc_regs@)
                    &&& pw.group_id == if g.wgmma_committed[cwg] {
                        Some((st.next_wgmma_group[wg as int] - 1) as nat)
                    } else {
                        None
                    }
                    &&& pw.result_words.len() == 128 && pw.result_ideals.len() == 128
                    &&& (forall|lt: int|
                        0 <= lt < 128 ==> (#[trigger] pw.result_words[lt]).dom() == regf32_seq_set(
                            pcs.cons_acc_regs@,
                        ) && pw.result_ideals[lt].dom() == regf32_seq_set(pcs.cons_acc_regs@))
                    &&& (forall|r: int| #[trigger]
                        pw.smem_rows.contains(r) ==> (sa <= r && r + 16 <= sa + (
                        lay.a_bytes as int)) || (sb <= r && r + 16 <= sb + (lay.b_bytes as int)))
                })
        })
        &&& (!in_block ==> g.wgmma_k[cwg] == 0 && !g.wgmma_committed[cwg] && wg_pws.len() == 0)
    }) by {
        let wg = (1 + cwg) as nat;
        assert(wg_cons_wg_ok(ctx, plan, st, g, cwg));
        assert forall|f: spec_fn(PendingWgmma) -> bool|
            (forall|pw: PendingWgmma| #[trigger] f(pw) == (pw.warpgroup == wg)) implies (
        #[trigger] st.pending_wgmmas.filter(f)) == st.pending_wgmmas.filter(wg_is_wg(wg)) by {
            assert(f =~= wg_is_wg(wg));
        }
    }
}

/// Isolated preservation of `wg_cons_wg_ok` for a single consumer warpgroup `cwg`
/// across any non-WGMMA step (e.g. `MbarrierArrive`, loop control, pure, wait, epilogue).
pub proof fn lemma_cons_wg_ok_frame(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
    cwg: int,
)
    requires
        wg_cons_inv(ctx, plan, pre, g),
        g.bar_done && g2.bar_done,
        0 <= cwg < plan.layout.cons_wgs as int,
        g2.wgmma_k.len() == plan.layout.cons_wgs as nat && g2.wgmma_k[cwg] == g.wgmma_k[cwg],
        g2.wgmma_committed.len() == plan.layout.cons_wgs as nat && g2.wgmma_committed[cwg]
            == g.wgmma_committed[cwg],
        post.pending_wgmmas == pre.pending_wgmmas || post.pending_wgmmas.filter(
            |pw: PendingWgmma| pw.warpgroup == (1 + cwg) as nat,
        ) == pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == (1 + cwg) as nat),
        post.wgmma_seen_fence == pre.wgmma_seen_fence || post.wgmma_seen_fence[1 + cwg]
            == pre.wgmma_seen_fence[1 + cwg],
        post.next_wgmma_group == pre.next_wgmma_group || post.next_wgmma_group[1 + cwg]
            == pre.next_wgmma_group[1 + cwg],
        ({
            let pcs = plan.pcs;
            let wg = (1 + cwg) as nat;
            let in_pre = pcs.cons_wgmma_fence_pc < pre.threads[128 * (wg as int)].pc
                && pre.threads[128 * (wg as int)].pc <= pcs.cons_wgmma_wait_pc;
            &&& (in_pre ==> post.wgmma_unfenced_f[wg as int] == pre.wgmma_unfenced_f[wg as int])
            &&& (forall|lt: int|
                0 <= lt < 128 ==> {
                    let pth = pre.threads[128 * (1 + cwg) + lt];
                    let qth = #[trigger] post.threads[128 * (1 + cwg) + lt];
                    &&& ((pcs.cons_wgmma_fence_pc < qth.pc && qth.pc <= pcs.cons_wgmma_wait_pc)
                        <==> (pcs.cons_wgmma_fence_pc < pth.pc && pth.pc <= pcs.cons_wgmma_wait_pc))
                    &&& (in_pre ==> qth == pth && g2.cons_iter[128 * cwg + lt] == g.cons_iter[128
                        * cwg + lt])
                })
            &&& (forall|lt: int|
                0 <= lt < 128 ==> (#[trigger] wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg + lt))
                    == wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg + lt))
        }),
    ensures
        wg_cons_wg_ok(ctx, plan, post, g2, cwg),
{
    lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg);
    let pcs = plan.pcs;
    let wg = (1 + cwg) as nat;
    assert(post.threads[128 * (1 + cwg) + 0int] == post.threads[128 * (wg as int)]);
    assert(wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg + 0int) == wg_cons_wgmma_iter(
        pcs,
        g,
        pre,
        128 * cwg + 0int,
    ));
    assert(wg_cons_wgmma_iter(pcs, g2, post, 128 * cwg) == wg_cons_wgmma_iter(
        pcs,
        g,
        pre,
        128 * cwg,
    ));
    if pcs.cons_wgmma_fence_pc < pre.threads[128 * (wg as int)].pc && pre.threads[128 * (
    wg as int)].pc <= pcs.cons_wgmma_wait_pc {
        assert(post.threads[128 * (1 + cwg) + 0int] == pre.threads[128 * (1 + cwg) + 0int]);
        assert(g2.cons_iter[128 * cwg + 0int] == g.cons_iter[128 * cwg + 0int]);
        assert forall|lt: int|
            #![trigger post.threads[128 * (1 + cwg) + lt]]
            #![trigger g2.cons_iter[128 * cwg + lt]]
            0 <= lt < 128 implies {
            &&& post.threads[128 * (1 + cwg) + lt] == pre.threads[128 * (1 + cwg) + lt]
            &&& g2.cons_iter[128 * cwg + lt] == g.cons_iter[128 * cwg + lt]
        } by {
            let _ = post.threads[128 * (1 + cwg) + lt];
        }
    } else {
        assert forall|lt: int| 0 <= lt < 128 implies !(pcs.cons_wgmma_fence_pc < (
        #[trigger] post.threads[128 * (1 + cwg) + lt]).pc <= pcs.cons_wgmma_wait_pc) by {
            let _ = pre.threads[128 * (1 + cwg) + lt];
        }
    }
}

} // verus!
