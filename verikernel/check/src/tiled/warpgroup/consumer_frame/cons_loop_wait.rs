//! Consumer WG `1..W` `MbarrierWaitParity(full[s])` step at `cons_wait_pc` preserving `wg_cta_inv`.
use super::super::plan_cons_valid::*;
use super::super::plan_geo::*;
use super::super::plan_valid::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_cons::*;
use super::super::slot_inv_ring::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::{WgCtx, WgPlan};
use super::cons_frame_inv::*;
use super::epi_geom::WgCvtCtx;
use super::mbar_model::*;
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated PC/symbolic info for `cons_wait_pc` and `cons_arr_empty_pc` (zero `wg_cta_inv`).
pub proof fn lemma_cons_mbar_pc_info(ctx: WgCtx, plan: WgPlan)
    requires
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let lines = ctx.lines();
            let sym = plan.sym_at@;
            &&& 0 < pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
                && pcs.cons_inc_pc < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc
                && pcs.cons_wait_label_pc + 1 == pcs.cons_wait_pc && pcs.cons_wait_pc + 1
                == pcs.cons_wait_bra_pc && pcs.cons_wait_bra_pc < pcs.cons_wgmma_fence_pc
                < pcs.cons_commit_pc && pcs.cons_commit_pc + 1 == pcs.cons_wgmma_wait_pc
                && pcs.cons_wgmma_wait_pc + 1 == pcs.cons_arr_empty_pc && pcs.cons_arr_empty_pc
                < pcs.cons_back_bra_pc < pcs.cons_exit_label_pc && pcs.cons_exit_label_pc
                < pcs.done_label_pc < pcs.ret_pc < lines.len()
            &&& pcs.cons_wgmma_pcs@.len() == lay.k_steps as nat
            &&& (forall|ks: int|
                0 <= ks < lay.k_steps as int ==> pcs.cons_wgmma_fence_pc < (
                #[trigger] pcs.cons_wgmma_pcs@[ks]) < pcs.cons_commit_pc)
            &&& match lines[pcs.cons_wait_pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierWaitParity {
                        target: MbarTarget::AddrReg { addr },
                        parity: ParityOperand::Reg { reg: pr },
                        pred,
                    },
                } => (addr.id as int) < sym[pcs.cons_wait_pc as int].r.len()
                    && sym[pcs.cons_wait_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
                    region: lay.full_region,
                    slot_stride: 8,
                    wg_a_off: false,
                    const_off: 0,
                } && (pr.id as int) < sym[pcs.cons_wait_pc as int].r.len()
                    && sym[pcs.cons_wait_pc as int].r[pr.id as int] == WgSymU32::RingParity && (
                pred.id as int) < sym[pcs.cons_wait_pc as int].p.len()
                    && sym[pcs.cons_wait_bra_pc as int] == WgSymFile {
                    p: sym[pcs.cons_wait_pc as int].p.update(pred.id as int, WgSymPred::WaitReady),
                    ..sym[pcs.cons_wait_pc as int]
                },
                _ => false,
            }
            &&& match lines[pcs.cons_arr_empty_pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierArrive { target: MbarTarget::AddrReg { addr } },
                } => (addr.id as int) < sym[pcs.cons_arr_empty_pc as int].r.len()
                    && sym[pcs.cons_arr_empty_pc as int].r[addr.id as int] == WgSymU32::SmemAddr {
                    region: lay.empty_region,
                    slot_stride: 8,
                    wg_a_off: false,
                    const_off: 0,
                } && sym[pcs.cons_arr_empty_pc as int + 1] == sym[pcs.cons_arr_empty_pc as int],
                _ => false,
            }
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
    reveal(wg_cons_epi_valid);
}

/// Helper: extract `MbarrierWaitParity(full[si])` args at `cons_wait_pc` for consumer `t = 128 + ct`.
pub proof fn lemma_cons_wait_full_args(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    t: int,
) -> (a: WgMbarWaitArgs)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        pre.threads[t].pc == plan.pcs.cons_wait_pc as nat,
    ensures
        ({
            let lay = plan.layout;
            let ct = t - 128;
            let k = g.cons_iter[ct];
            let si = k % (lay.stages as nat);
            let ep = k / (lay.stages as nat);
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            &&& cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
            &&& k < lay.trips()
            &&& a.t == t && a.addr == fm && a.cur == ep && a.bit == (ep % 2) as int
                && !a.init_empty_poll
            &&& ctx.lines()[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierWaitParity {
                    target: a.target,
                    parity: a.parity,
                    pred: a.pred,
                },
            })
            &&& a.pred.id < pre.threads[t].p.len()
            &&& wgmma_reg_hazard_free(
                pre.pending_wgmmas,
                t,
                KernelInst::MbarrierWaitParity { target: a.target, parity: a.parity, pred: a.pred },
            )
            &&& resolve_mbar_target(&ctx.l, ctx.place(), pre.threads[t], a.target) == Some(a.addr)
            &&& verikernel_model::satisfaction::grouped::barrier::transaction::resolve_parity(
                pre.threads[t],
                a.parity,
            ) == Some(a.bit)
            &&& barrier_visible_to(pre, t, a.addr)
            &&& a.cur == wg_cursor_val(pre.consumer_cursor[t], a.addr)
            &&& phase::waiting_for(pre.barriers[a.addr], a.cur, a.bit)
            &&& phase::parity_passes(pre.barriers[a.addr], a.bit) == a.ready_allowed
            &&& (a.ready_allowed <==> match g.slots[si as int] {
                SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct],
                _ => false,
            })
            &&& (pre.barrier_phase_vclock.dom().contains((a.addr, a.cur))
                ==> pre.barrier_phase_vclock[(a.addr, a.cur)].len() == ctx.n_threads())
        }),
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_cons_mbar_pc_info(ctx, plan);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    let ep = k / stgs;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    lemma_mod_bound(k as int, stgs as int);
    let (addr, pr, pred) = match ctx.lines()[pcs.cons_wait_pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity {
                target: MbarTarget::AddrReg { addr },
                parity: ParityOperand::Reg { reg: pr },
                pred,
            },
        } => (addr, pr, pred),
        _ => (Reg32 { id: 0 }, Reg32 { id: 0 }, Pred { id: 0 }),
    };
    let target = MbarTarget::AddrReg { addr };
    let parity = ParityOperand::Reg { reg: pr };
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_slots_inv(ctx, plan, pre, g) && wg_cons_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    let cwg = ct / 128;
    let wg = (1 + cwg) as nat;
    assert(k < lay.trips() && g.cons_iter.len() == lay.cons_threads()
        && plan.sym_at@[pcs.cons_wait_pc as int].matches_thread(
        wg_eval_env(ctx, plan, t, k),
        pre.threads[t],
    ) && wg_cursor_val(pre.consumer_cursor[t], fm) == slot_laps_done(k, stgs, si)
        && pre.pending_wgmmas.filter(|pw: PendingWgmma| pw.warpgroup == wg).len() == 0) by {
        reveal(wg_cons_inv);
        let lt = ct % 128;
        assert(0 <= ct < lay.cons_threads() && 128 + ct == t && 0 <= cwg < lay.cons_wgs as int && 0
            <= lt < 128);
        assert(128 * (1 + cwg) + lt == t);
        assert(pre.threads[128 + ct].pc == pcs.cons_wait_pc as nat);
        assert(g.wgmma_k[cwg] <= lay.k_steps as nat);
        assert(pre.threads[128 * (1 + cwg) + lt].pc == pcs.cons_wait_pc as nat);
        assert(pre.threads[128 * (1 + cwg)].pc <= pcs.cons_wgmma_fence_pc || pre.threads[128 * (1
            + cwg)].pc > pcs.cons_wgmma_wait_pc) by {
            if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg)].pc && pre.threads[128 * (1
                + cwg)].pc <= pcs.cons_wgmma_wait_pc {
                assert(pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg) + lt].pc);
            }
        }
        assert(wg_cursor_val(
            pre.consumer_cursor[128 + ct],
            lay.full_bar_addr(&ctx.l, ctx.place(), si),
        ) == slot_laps_done(k, stgs, si));
    }
    lemma_wg_plan_env_valid(ctx, plan, t, k);
    lemma_wg_ring_bar_bound(ctx, plan, si, true);
    lemma_slot_laps_step(k, stgs, si);
    assert(wgmma_reg_hazard_free(
        pre.pending_wgmmas,
        t,
        KernelInst::MbarrierWaitParity { target, parity, pred },
    )) by {
        lemma_wg_filter_empty_implies_none(pre.pending_wgmmas, wg);
        assert((t / 128) as nat == wg);
    }
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_threads_well_formed(pre)
        && barrier_visible_to(pre, t, fm) && (pre.barrier_phase_vclock.dom().contains((fm, ep))
        ==> pre.barrier_phase_vclock[(fm, ep)].len() == ctx.n_threads())) by {
        reveal(wg_prologue_inv);
        assert(pre.barriers.dom().contains(fm));
    }
    assert(resolve_mbar_target(&ctx.l, ctx.place(), pre.threads[t], target) == Some(fm)
        && verikernel_model::satisfaction::grouped::barrier::transaction::resolve_parity(
        pre.threads[t],
        parity,
    ) == Some((ep % 2) as int) && pred.id < pre.threads[t].p.len()) by {
        reveal(WgSymFile::matches_thread);
        let env = wg_eval_env(ctx, plan, t, k);
        assert(plan.sym_at@[pcs.cons_wait_pc as int].r[addr.id as int].eval(env) == Some(fm));
        assert(pre.threads[t].r[addr.id as int] == Some(fm));
        assert(spec_current_r(pre.threads[t], addr) == Ok(fm));
        assert(plan.sym_at@[pcs.cons_wait_pc as int].r[pr.id as int].eval(env) == Some(
            (ep % 2) as int,
        ));
        assert(pre.threads[t].r[pr.id as int] == Some((ep % 2) as int));
        assert(spec_current_r(pre.threads[t], pr) == Ok((ep % 2) as int));
        assert(verikernel_model::launch::placement::general_binding(
            &ctx.l,
            ctx.place(),
            lay.full_region,
        ) is Some);
    }
    let fb = pre.barriers[fm];
    let ready = phase::parity_passes(fb, (ep % 2) as int);
    assert(phase::waiting_for(fb, ep, (ep % 2) as int) && (ready <==> match g.slots[si as int] {
        SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct],
        _ => false,
    })) by {
        reveal(wg_slots_inv);
        assert(pre.barriers[lay.full_bar_addr(&ctx.l, ctx.place(), si)].expected == 1);
        assert(wg_cons_done_k(pcs, g, pre, ct) == k);
        match g.slots[si as int] {
            SlotPhase::Empty { epoch } => {
                assert(epoch == ep && fb.generation == ep);
            },
            SlotPhase::Filling { epoch, .. } => {
                assert(epoch == ep && fb.generation == ep);
            },
            SlotPhase::Readable { epoch, arrived } => {
                if arrived[ct] {
                    assert(ep == epoch + 1 && fb.generation == ep);
                } else {
                    assert(ep == epoch && fb.generation == ep + 1);
                }
            },
        }
    }
    WgMbarWaitArgs {
        t,
        target,
        parity,
        pred,
        addr: fm,
        bit: (ep % 2) as int,
        cur: ep,
        init_empty_poll: false,
        ready_allowed: ready,
    }
}

/// Isolated `wg_cons_inv` preservation for `MbarrierWaitParity(full[si])`.
proof fn lemma_cons_wait_cons_inv(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
    ready: bool,
)
    requires
        wg_cons_inv(ctx, plan, pre, g),
        plan.layout.stages >= 2 && plan.layout.cons_wgs >= 1,
        g.bar_done && 128 <= t < ctx.n_threads() && ctx.n_threads() == 128
            + plan.layout.cons_threads(),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let stgs = lay.stages as nat;
            let ct = t - 128;
            let k = g.cons_iter[ct];
            let si = k % stgs;
            let ep = k / stgs;
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let wp = wg_wait_pred(ctx.lines(), pcs.cons_wait_pc);
            &&& pcs.bar_sync_pc < pcs.split_bra_pc < pcs.cons_label_pc < pcs.cons_inc_pc
                < pcs.cons_hdr_pc < pcs.cons_cond_bra_pc < pcs.cons_wait_label_pc < pcs.cons_wait_pc
            &&& pcs.cons_wait_pc + 1 == pcs.cons_wait_bra_pc && pcs.cons_wait_bra_pc
                < pcs.cons_wgmma_fence_pc
            &&& pcs.cons_wgmma_fence_pc < pcs.cons_wgmma_wait_pc < pcs.cons_arr_empty_pc
                < pcs.cons_back_bra_pc < pcs.cons_exit_label_pc < pcs.done_label_pc < pcs.ret_pc
            &&& k < lay.trips() && pre.threads[t].pc == pcs.cons_wait_pc as nat
            &&& post.threads[t].pc == pcs.cons_wait_bra_pc as nat
            &&& (wp.id as int) < post.threads[t].p.len() && post.threads[t].p[wp.id as int] == Some(
                ready,
            )
            &&& post.threads[t].f == pre.threads[t].f
            &&& (forall|ct2: int|
                0 <= ct2 < lay.cons_threads() && ct2 != ct ==> #[trigger] post.threads[128 + ct2]
                    == pre.threads[128 + ct2])
            &&& plan.sym_at@[pcs.cons_wait_bra_pc as int].matches_thread(
                wg_eval_env(ctx, plan, t, k),
                post.threads[t],
            )
            &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
                == pre.wg_branch_history
            &&& post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            &&& post.pending_wgmmas == pre.pending_wgmmas && post.wgmma_seen_fence
                == pre.wgmma_seen_fence
            &&& post.wgmma_unfenced_f == pre.wgmma_unfenced_f && post.next_wgmma_group
                == pre.next_wgmma_group
            &&& (forall|ct2: int|
                0 <= ct2 < lay.cons_threads() && ct2 != ct ==> #[trigger] post.consumer_cursor[128
                    + ct2] == pre.consumer_cursor[128 + ct2])
            &&& (forall|s2: nat|
                s2 < stgs && s2 != si ==> {
                    let f2 = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s2);
                    wg_cursor_val(post.consumer_cursor[t], f2) == wg_cursor_val(
                        pre.consumer_cursor[t],
                        f2,
                    )
                })
            &&& wg_cursor_val(post.consumer_cursor[t], fm) == if ready {
                ep + 1
            } else {
                ep
            }
            &&& (forall|s2: nat|
                s2 < stgs ==> {
                    let f2 = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s2);
                    pre.barriers[f2].observed ==> post.barriers[f2].observed
                })
            &&& (forall|u: int, mb: int|
                0 <= u < ctx.n_threads() && #[trigger] pre.tma_acquired[u].dom().contains(mb)
                    ==> post.tma_acquired[u].dom().contains(mb) && post.tma_acquired[u][mb]
                    >= pre.tma_acquired[u][mb])
            &&& (ready ==> post.barriers[fm].observed && tma_has_acquired(
                post.tma_acquired[t],
                fm,
                ep,
            ) && match g.slots[si as int] {
                SlotPhase::Readable { epoch, arrived } => epoch == ep && !arrived[ct],
                _ => false,
            })
        }),
    ensures
        wg_cons_inv(ctx, plan, post, g),
{
    reveal(wg_cons_inv);
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    lemma_mod_bound(k as int, stgs as int);
    lemma_slot_laps_step(k, stgs, si);
    assert(pre.threads[128 + ct] == pre.threads[t]);
    assert(wg_passed_wait(
        ctx.lines(),
        pcs.cons_wait_pc,
        pcs.cons_wait_bra_pc,
        pcs.cons_arr_empty_pc,
        post.threads[t],
    ) == ready);
    assert(wg_passed_wait(
        ctx.lines(),
        pcs.cons_wait_pc,
        pcs.cons_wait_bra_pc,
        pcs.cons_back_bra_pc,
        post.threads[t],
    ) == ready);
    assert forall|ct2: int|
        #![trigger post.threads[128 + ct2]]
        0 <= ct2 < lay.cons_threads() implies wg_cons_thread_ok(ctx, plan, post, g, ct2) by {
        assert(0 <= 128 + ct2 < pre.threads.len());
        if ct2 == ct {
            assert(128 + ct == t);
            assert forall|a: int| 0 <= a < lay.num_acc() implies {
                let reg = #[trigger] pcs.cons_acc_regs@[a];
                let iv_post = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
                let iv_pre = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
                ideal_reg(post.threads[t], iv_post, reg) == ideal_reg(pre.threads[t], iv_pre, reg)
            } by {}
        } else {
            assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
        }
    }
    assert forall|cwg2: int|
        #![trigger g.wgmma_k[cwg2]]
        0 <= cwg2 < lay.cons_wgs as int implies wg_cons_wg_ok(ctx, plan, post, g, cwg2) by {
        lemma_wg_cons_wg_elim(ctx, plan, pre, g, cwg2);
        assert(0 <= 128 * cwg2 < lay.cons_threads() && 128 + 128 * cwg2 == 128 * (1 + cwg2));
        assert(post.threads[128 * (1 + cwg2)] == pre.threads[128 * (1 + cwg2)] || 128 * (1 + cwg2)
            == t);
        assert forall|lt: int| 0 <= lt < 128 implies {
            &&& (128 * (1 + cwg2) + lt == t || #[trigger] post.threads[128 * (1 + cwg2) + lt]
                == pre.threads[128 * (1 + cwg2) + lt])
            &&& ((pcs.cons_wgmma_fence_pc < post.threads[128 * (1 + cwg2) + lt].pc
                && post.threads[128 * (1 + cwg2) + lt].pc <= pcs.cons_wgmma_wait_pc) <==> (
            pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2) + lt].pc && pre.threads[128 * (1
                + cwg2) + lt].pc <= pcs.cons_wgmma_wait_pc))
        } by {
            let ct2 = 128 * cwg2 + lt;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt && 128 + ct2
                < pre.threads.len());
            if ct2 != ct {
                assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
            }
        }
        assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] wg_cons_wgmma_iter(
            pcs,
            g,
            post,
            128 * cwg2 + lt,
        )) == wg_cons_wgmma_iter(pcs, g, pre, 128 * cwg2 + lt) by {
            let ct2 = 128 * cwg2 + lt;
            assert(0 <= ct2 < lay.cons_threads() && 128 + ct2 == 128 * (1 + cwg2) + lt && 128 + ct2
                < pre.threads.len());
            if ct2 != ct {
                assert(post.threads[128 + ct2] == pre.threads[128 + ct2]);
            }
        }
        if pcs.cons_wgmma_fence_pc < pre.threads[128 * (1 + cwg2)].pc && pre.threads[128 * (1
            + cwg2)].pc <= pcs.cons_wgmma_wait_pc {
            assert(pcs.cons_wgmma_fence_pc < post.threads[128 * (1 + cwg2) + 0int].pc
                && post.threads[128 * (1 + cwg2) + 0int].pc <= pcs.cons_wgmma_wait_pc);
        }
    }
    lemma_wg_cons_inv_intro(ctx, plan, post, g);
}

/// Consumer `MbarrierWaitParity(full[si])` step at `cons_wait_pc` preserves `wg_cta_inv`.
pub proof fn lemma_cons_wait_full_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        pre.threads[t].pc == plan.pcs.cons_wait_pc as nat,
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            t,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_wg_layout_dims(ctx, plan);
    lemma_cons_mbar_pc_info(ctx, plan);
    let a = lemma_cons_wait_full_args(ctx, plan, pre, g, t);
    let mctx = WgCvtCtx {
        s: ctx.s,
        l: ctx.l,
        inp: ctx.inp,
        place: ctx.place(),
        lines: ctx.lines(),
        members: ctx.members,
    };
    let (ps, pr) = lemma_wg_mbar_wait_model(mctx, pre, a);
    assert(post == ps || (a.ready_allowed && post == pr));
    let ready = post == pr && a.ready_allowed;
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let ct = t - 128;
    let k = g.cons_iter[ct];
    let si = k % stgs;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    lemma_mod_bound(k as int, stgs as int);
    lemma_wg_plan_env_valid(ctx, plan, t, k);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    let env = wg_eval_env(ctx, plan, t, k);
    assert(wg_prologue_inv(ctx, plan, pre, g) && wg_reg_inv(ctx, plan, pre, g) && wg_slots_inv(
        ctx,
        plan,
        pre,
        g,
    ) && wg_prod_inv(ctx, plan, pre, g) && wg_cons_inv(ctx, plan, pre, g) && wg_epi_inv(
        ctx,
        plan,
        pre,
        g,
    )) by {
        reveal(wg_cta_inv);
    }
    assert(g.wg_reg_done.len() > 0 && g.slots.len() == stgs) by {
        reveal(wg_reg_inv);
        reveal(wg_slots_inv);
    }
    assert(plan.sym_at@[pcs.cons_wait_pc as int].matches_thread(env, pre.threads[t])) by {
        reveal(wg_cons_inv);
        assert(0 <= ct < lay.cons_threads() && 128 + ct == t);
        assert(pre.threads[128 + ct].pc == pcs.cons_wait_pc as nat);
    }
    lemma_matches_update_p(
        plan.sym_at@[pcs.cons_wait_pc as int],
        env,
        pre.threads[t],
        a.pred.id,
        WgSymPred::WaitReady,
        ready,
    );
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert forall|s2: nat| s2 < stgs implies {
        let f2 = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s2);
        let e2 = lay.empty_bar_addr(&ctx.l, ctx.place(), s2);
        post.barriers[e2] == pre.barriers[e2] && (s2 != si ==> post.barriers[f2]
            == pre.barriers[f2])
    } by {
        if s2 != si {
            assert(!spans_overlap(fm, 8, lay.full_bar_addr(&ctx.l, ctx.place(), s2), 8));
        }
        assert(!spans_overlap(fm, 8, lay.empty_bar_addr(&ctx.l, ctx.place(), s2), 8));
    }
    match plan.epilogue {
        super::super::WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } => {
            let eb = crate::tiled::pipeline::sym_val::region_base_addr(
                &ctx.l,
                ctx.place(),
                epi_bar_region,
            )->Some_0;
            assert(!spans_overlap(eb, 8, fm, 8));
        },
        _ => {},
    }
    lemma_cons_frame_prologue(ctx, plan, pre, post, g, g);
    lemma_cons_frame_reg(ctx, plan, pre, post, g, g);
    lemma_cons_frame_prod(ctx, plan, pre, post, g, g);
    lemma_cons_frame_epi_loop(ctx, plan, pre, post, g, g);
    assert forall|ct2: int| 0 <= ct2 < lay.cons_threads() implies #[trigger] wg_cons_done_k(
        pcs,
        g,
        post,
        ct2,
    ) == wg_cons_done_k(pcs, g, pre, ct2) by {
        assert(0 <= 128 + ct2 < pre.threads.len());
    }
    lemma_cons_wait_slots_inv(ctx, plan, pre, post, g, t, si);
    assert(wg_wait_pred(ctx.lines(), pcs.cons_wait_pc) == a.pred);
    assert forall|s2: nat| s2 < stgs && s2 != si implies {
        let f2 = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s2);
        wg_cursor_val(post.consumer_cursor[t], f2) == wg_cursor_val(pre.consumer_cursor[t], f2)
    } by {
        assert(!spans_overlap(fm, 8, lay.full_bar_addr(&ctx.l, ctx.place(), s2), 8));
    }
    lemma_cons_wait_cons_inv(ctx, plan, pre, post, g, t, ready);
    assert(wg_cta_inv(ctx, plan, post, g)) by {
        reveal(wg_cta_inv);
    }
    g
}

} // verus!
