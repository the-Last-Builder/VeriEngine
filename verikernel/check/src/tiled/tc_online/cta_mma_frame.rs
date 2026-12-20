//! Pure single-thread CTA invariant preservation and other-thread local frame
//! for Blackwell (`TcBackend::MmaSync`).
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
pub use super::cta_mma_frame_smem::*;
use super::cta_mma_inv::*;
use super::cta_mma_ld_aux::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
pub use super::cta_mma_swz::*;
pub use super::cta_mma_th_frame::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Shared register-preservation predicate for pure single-thread steps in Stage 1/2.
pub open spec fn mma_pure_step_ok(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int) -> bool {
    let pcs = ctx.plan.pcs;
    let pc = pre.threads[t].pc;
    let th0 = pre.threads[t];
    let th1 = post.threads[t];
    let lsc = ctx.plan.lp.lsc@;
    let s = ctx.plan.lp.s_regs@;
    &&& (mma_in_s1(pcs, pc) && pc + 1 < pcs.after_s1_pc as nat) || (mma_in_s2(pcs, pc) && pc + 1
        < pcs.arrive_ce_pc as nat)
    &&& th1.pc == pc + 1 && spec_state_well_formed(th1) && spec_same_register_shape(th0, th1)
    &&& th1.mem == th0.mem && th1.rd == th0.rd && th1.p == th0.p
    &&& (forall|id: int|
        0 <= id < th0.r.len() && (persist_r_ids(&ctx.plan.regs).contains(id as u32)
            || loop_state_r_ids(&ctx.plan.regs).contains(id as u32) || id == lsc[14].id || id
            == lsc[15].id || (mma_in_s1(pcs, pc) && id == lsc[13].id) || (mma_in_s2(pcs, pc)
            && exists|k: int| 0 <= k < 8 && id == (#[trigger] lsc[k]).id)) ==> th1.r[id]
            == th0.r[id])
    &&& (forall|id: int|
        0 <= id < th0.f.len() && !(mma_in_s1(pcs, pc) && exists|si: int|
            0 <= si < 16 && id == (#[trigger] s[si]).id) ==> th1.f[id] == th0.f[id]
            && post.ideal_regs[t].get(id as u32) == pre.ideal_regs[t].get(id as u32))
    &&& (mma_in_s2(pcs, pc) ==> forall|k: int, h: int|
        0 <= k < 8 && 0 <= h < 2 ==> post.packed_regs[t].get((lsc[k].id, h))
            == pre.packed_regs[t].get((lsc[k].id, h)))
}

/// Isolated base clauses 1..5 preservation for pure single-thread steps.
#[verifier::rlimit(30)]
proof fn lemma_mma_pure_base_ok(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128,
        cta_nonbranch_frame(pre, post, t),
        mma_pure_step_ok(ctx, pre, post, t),
    ensures
        tc_inv_shapes(ctx, post, g),
        tc_inv_barriers(ctx, post, g),
        tc_inv_smem(ctx, post, g),
        tc_inv_pending(ctx, post, g),
        tc_inv_events(ctx, post, g),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    let pcs = ctx.plan.pcs;
    assert(pre.threads[t].pc < ctx.lines().len());
    assert(g.q_phase is Ready) by {
        reveal(tc_mma_local_inv);
        reveal(mma_global_inv);
        assert(pcs.loop_hdr_pc as nat <= pre.threads[t].pc && pre.threads[t].pc
            <= pcs.epi_bar0_pc as nat);
    }
    assert(tc_inv_shapes(ctx, post, g));
    assert(tc_inv_barriers(ctx, post, g)) by {
        reveal(tc_inv_barriers);
        assert(post.threads[0].pc > (pcs.bar0_pc - 2) as nat <==> pre.threads[0].pc > (pcs.bar0_pc
            - 2) as nat) by {
            if t != 0 {
                assert(post.threads[0] == pre.threads[0]);
            }
        }
        assert forall|si: nat| si < ctx.geo().stages implies #[trigger] ctx.full_bar_addr(si)
            == ctx.full_bar_addr(0) + 8 * (si as int) by {}
        assert forall|u: int| 0 <= u < 128 implies {
            let gt = #[trigger] g.th[u];
            let qb = ctx.q_bar_addr();
            &&& (post.threads[u].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(
                post,
                u,
                qb,
            ) && (forall|si: nat|
                si < ctx.geo().stages ==> barrier_visible_to(
                    post,
                    u,
                    #[trigger] ctx.full_bar_addr(si),
                ) && barrier_visible_to(post, u, ctx.empty_bar_addr(si))))
            &&& (gt.q_waited ==> post.consumer_cursor[u].get(qb) == Some(1nat) && tma_has_acquired(
                post.tma_acquired[u],
                qb,
                0nat,
            ))
            &&& (!gt.q_waited ==> !post.consumer_cursor[u].dom().contains(qb))
            &&& (forall|si: nat|
                si < ctx.geo().stages ==> {
                    let fm = #[trigger] ctx.full_bar_addr(si);
                    let lap = gt.slot_laps[si as int];
                    &&& (lap == 0 ==> !post.consumer_cursor[u].dom().contains(fm))
                    &&& (lap > 0 ==> post.consumer_cursor[u].get(fm) == Some(lap)
                        && tma_has_acquired(post.tma_acquired[u], fm, (lap - 1) as nat))
                })
            &&& (u == 0 ==> forall|si: nat|
                si < ctx.geo().stages ==> {
                    let em = #[trigger] ctx.empty_bar_addr(si);
                    let lap = gt.empty_laps[si as int];
                    &&& (lap == 0 ==> !post.consumer_cursor[0].dom().contains(em))
                    &&& (lap > 0 ==> post.consumer_cursor[0].get(em) == Some(lap))
                })
        } by {
            assert(pre.threads[u].pc < ctx.lines().len() && g.th[u].iter <= ctx.num_iters());
            if u != t {
                assert(post.threads[u] == pre.threads[u]);
            }
        }
    }
    lemma_mma_pure_smem_ok(ctx, pre, post, g, g);
    assert(tc_inv_pending(ctx, post, g)) by {
        reveal(tc_inv_pending);
    }
    assert(tc_inv_events(ctx, post, g)) by {
        reveal(tc_inv_events);
    }
}

/// Isolated `tc_th_persist_ok` preservation on thread `t`.
proof fn lemma_mma_pure_persist_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        0 <= t < 128,
        cta_nonbranch_frame(pre, post, t),
        mma_pure_step_ok(ctx, pre, post, t),
        tc_th_persist_ok(ctx, pre, g, t),
    ensures
        tc_th_persist_ok(ctx, post, g, t),
{
    lemma_mma_ctx_facts(ctx);
    lemma_mma_fregs_distinct(ctx);
    reveal(tc_inv_shapes);
    assert(pre.threads[t].pc < ctx.lines().len());
    let pr = persist_r_ids(&ctx.plan.regs);
    let ls = loop_state_r_ids(&ctx.plan.regs);
    let r = &ctx.plan.regs;
    assert(pr.contains(r.head.id) && pr.contains(r.batch.id) && pr.contains(r.kv_head.id)
        && pr.contains(r.q_cta_row0.id) && pr.contains(r.kv_limit.id) && pr.contains(r.q_wg_row0.id)
        && pr.contains(r.arena_base.id) && pr.contains(r.full_base.id) && pr.contains(
        r.empty_base.id,
    ) && pr.contains(r.q_wg_smem.id) && pr.contains(r.d0.id) && pr.contains(r.row0_glob.id)
        && pr.contains(r.pair.id) && pr.contains(r.lane_lo16.id) && pr.contains(r.col_lane.id)
        && pr.contains(r.row1_glob->Some_0.id) && pr.contains(r.warp_row->Some_0.id));
    if ctx.geo().d_halves == 2 {
        assert(pr.contains(r.d64->Some_0.id));
    }
    assert(ls.contains(r.kv_j.id) && ls.contains(r.c_slot.id) && ls.contains(r.c_par.id)
        && ls.contains(r.p_slot.id) && ls.contains(r.p_par.id) && ls.contains(r.k_prod.id));
    if mma_in_s1(ctx.plan.pcs, pre.threads[t].pc) {
        assert(g.th[t].o_acc[0].t == g.th[t].iter as int && g.th[t].o_acc[2].t
            == g.th[t].iter as int);
        assert(post.threads[t].f[r.m0.id as int] == pre.threads[t].f[r.m0.id as int]
            && post.threads[t].f[r.m1.id as int] == pre.threads[t].f[r.m1.id as int]
            && post.threads[t].f[r.l0.id as int] == pre.threads[t].f[r.l0.id as int]
            && post.threads[t].f[r.l1.id as int] == pre.threads[t].f[r.l1.id as int]);
        assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() as int implies {
            let or = ctx.plan.regs.o_regs@[oi];
            let _ = #[trigger] g.th[t].o_acc[oi];
            spec_current_f(post.threads[t], or) == spec_current_f(pre.threads[t], or)
                && post.ideal_regs[t].get(or.id) == pre.ideal_regs[t].get(or.id)
        } by {
            assert(post.threads[t].f[ctx.plan.regs.o_regs@[oi].id as int]
                == pre.threads[t].f[ctx.plan.regs.o_regs@[oi].id as int]);
        }
    }
}

/// Isolated `tc_th_loop_ok` preservation on thread `t`.
proof fn lemma_mma_pure_loop_ok(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        0 <= t < 128,
        cta_nonbranch_frame(pre, post, t),
        mma_pure_step_ok(ctx, pre, post, t),
        tc_th_loop_ok(ctx, pre, g, t),
    ensures
        tc_th_loop_ok(ctx, post, g, t),
{
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    lemma_mma_fregs_distinct(ctx);
    reveal(tc_inv_shapes);
    assert(pre.threads[t].pc < ctx.lines().len());
    let lsc = ctx.plan.lp.lsc@;
    let r = &ctx.plan.regs;
    assert(post.threads[t].r[lsc[14].id as int] == pre.threads[t].r[lsc[14].id as int]
        && post.threads[t].r[lsc[15].id as int] == pre.threads[t].r[lsc[15].id as int]);
    if mma_in_s1(ctx.plan.pcs, pre.threads[t].pc) {
        assert(post.threads[t].r[lsc[13].id as int] == pre.threads[t].r[lsc[13].id as int]);
    }
    if mma_in_s2(ctx.plan.pcs, pre.threads[t].pc) {
        assert(g.th[t].o_tile[0].lo == (g.th[t].iter * 32) as int && g.th[t].o_tile[2].lo == (
        g.th[t].iter * 32) as int);
        assert(post.threads[t].f[r.m0.id as int] == pre.threads[t].f[r.m0.id as int]
            && post.threads[t].f[r.m1.id as int] == pre.threads[t].f[r.m1.id as int]
            && post.threads[t].f[r.l0.id as int] == pre.threads[t].f[r.l0.id as int]
            && post.threads[t].f[r.l1.id as int] == pre.threads[t].f[r.l1.id as int]
            && post.ideal_regs[t].get(r.m0.id) == pre.ideal_regs[t].get(r.m0.id)
            && post.ideal_regs[t].get(r.m1.id) == pre.ideal_regs[t].get(r.m1.id)
            && post.ideal_regs[t].get(r.l0.id) == pre.ideal_regs[t].get(r.l0.id)
            && post.ideal_regs[t].get(r.l1.id) == pre.ideal_regs[t].get(r.l1.id));
        assert forall|k: int| 0 <= k < 8 implies {
            let prk = #[trigger] lsc[k];
            spec_current_r(post.threads[t], prk) == spec_current_r(pre.threads[t], prk)
                && post.packed_regs[t].get((prk.id, 0int)) == pre.packed_regs[t].get((prk.id, 0int))
                && post.packed_regs[t].get((prk.id, 1int)) == pre.packed_regs[t].get((prk.id, 1int))
        } by {
            assert(post.threads[t].r[lsc[k].id as int] == pre.threads[t].r[lsc[k].id as int]);
        }
    }
}

/// Preserve all 6 clauses of `tc_cta_inv` under any pure single-thread step in Stage 1 or Stage 2.
pub proof fn lemma_mma_pure_preserves_cta_inv(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128,
        cta_nonbranch_frame(pre, post, t),
        mma_pure_step_ok(ctx, pre, post, t),
    ensures
        tc_cta_inv(ctx, post, g),
{
    lemma_mma_ctx_facts(ctx);
    lemma_mma_pure_base_ok(ctx, pre, post, g, t);
    let pcs = ctx.plan.pcs;
    assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc < ctx.lines().len());
    }
    lemma_mma_pure_persist_ok(ctx, pre, post, g, t);
    lemma_mma_pure_loop_ok(ctx, pre, post, g, t);
    assert(tc_inv_threads(ctx, post, g)) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_threads);
        assert forall|u: int| 0 <= u < 128 implies {
            let pc = (#[trigger] post.threads[u]).pc;
            if pc < pcs.loop_hdr_pc as nat {
                tc_th_prologue_ok(ctx, post, g, u)
            } else if pc < pcs.loop_exit_pc as nat {
                tc_th_persist_ok(ctx, post, g, u) && tc_th_loop_ok(ctx, post, g, u)
            } else {
                tc_th_persist_ok(ctx, post, g, u) && tc_th_epi_ok(ctx, post, g, u)
            }
        } by {
            if u != t {
                lemma_tc_th_unchanged(ctx, pre, post, g, g, u);
            }
        }
    }
}

/// Extract per-thread local invariant from opaque `tc_mma_local_inv` without exposing quantifiers.
pub proof fn lemma_mma_local_at(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, st, g),
        tc_mma_local_inv(ctx, st, g),
        0 <= t < 128,
    ensures
        ctx.plan.pcs.stage1_pc as nat <= st.threads[t].pc && st.threads[t].pc
            <= ctx.plan.pcs.after_s1_pc as nat ==> mma_th_s1_inv(ctx, st, g, t),
        ctx.plan.pcs.stage2_pc as nat <= st.threads[t].pc && st.threads[t].pc
            <= ctx.plan.pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(ctx, st, g, t),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_mma_local_inv);
}

/// Reassemble opaque `tc_mma_local_inv` after a pure single-thread step on thread `t`.
pub proof fn lemma_mma_pure_close_local(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128,
        cta_nonbranch_frame(pre, post, t),
        ({
            let pcs = ctx.plan.pcs;
            let pc = pre.threads[t].pc;
            &&& (mma_in_s1(pcs, pc) && pc + 1 < pcs.after_s1_pc as nat && mma_th_s1_inv(
                ctx,
                post,
                g2,
                t,
            )) || (mma_in_s2(pcs, pc) && pc + 1 < pcs.arrive_ce_pc as nat && mma_th_s2_inv(
                ctx,
                post,
                g2,
                t,
            ))
            &&& post.threads[t].pc == pc + 1
            &&& g2.q_phase == g.q_phase && g2.slots == g.slots && g2.row_scores == g.row_scores
            &&& g2.th.len() == 128 && g2.th[t].iter == g.th[t].iter && g2.th[t].o_tile
                == g.th[t].o_tile
            &&& (forall|u: int| 0 <= u < 128 && u != t ==> (#[trigger] g2.th[u]) == g.th[u])
        }),
    ensures
        tc_mma_local_inv(ctx, post, g2),
{
    lemma_mma_ctx_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_mma_local_inv);
    let pcs = ctx.plan.pcs;
    assert(pre.threads[t].pc < ctx.lines().len());
    assert(mma_global_inv(ctx, post, g2)) by {
        reveal(mma_global_inv);
        assert(pcs.loop_hdr_pc as nat <= pre.threads[t].pc && pre.threads[t].pc
            <= pcs.epi_bar0_pc as nat);
        assert(pre.threads[t].pc > pcs.bar0_pc as nat);
        assert(g.q_phase is Ready && pre.threads[0].pc > (pcs.bar0_pc - 2) as nat);
        assert(post.threads[0].pc > (pcs.bar0_pc - 2) as nat);
        assert forall|k: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(k) implies post.barrier_phase_vclock[k].len()
            == 128 by {
            assert(pre.barrier_phase_vclock.dom().contains(k));
        }
        assert forall|gw: int, lane: int| 0 <= gw < 4 && 0 <= lane < 32 implies mma_effective_iter(
            pcs,
            g2.th[32 * gw + lane].iter,
            (#[trigger] post.threads[32 * gw + lane]).pc,
        ) == mma_effective_iter(pcs, g2.th[32 * gw].iter, post.threads[32 * gw].pc) by {
            assert(pre.threads[32 * gw + lane].pc < ctx.lines().len());
            assert(pre.threads[32 * gw].pc < ctx.lines().len());
        }
    }
    assert forall|u: int| 0 <= u < 128 implies {
        let pcu = (#[trigger] post.threads[u]).pc;
        &&& (pcs.stage1_pc as nat <= pcu && pcu <= pcs.after_s1_pc as nat ==> mma_th_s1_inv(
            ctx,
            post,
            g2,
            u,
        ))
        &&& (pcs.stage2_pc as nat <= pcu && pcu <= pcs.arrive_ce_pc as nat ==> mma_th_s2_inv(
            ctx,
            post,
            g2,
            u,
        ))
    } by {
        assert(pre.threads[u].pc < ctx.lines().len());
        if u != t {
            let pcu = post.threads[u].pc;
            if pcs.stage1_pc as nat <= pcu && pcu <= pcs.after_s1_pc as nat {
                assert(mma_th_s1_inv(ctx, pre, g, u));
                lemma_mma_th_s1_inv_frame(ctx, pre, post, g, g2, u);
            }
            if pcs.stage2_pc as nat <= pcu && pcu <= pcs.arrive_ce_pc as nat {
                assert(mma_th_s2_inv(ctx, pre, g, u));
                assert(match g2.slots[tc_c_slot(ctx.geo().stages as nat, g2.th[u].iter) as int] {
                    TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[u].iter
                        && !arrived[u],
                    _ => false,
                }) by {
                    reveal(mma_th_s2_inv);
                    reveal(mma_s2_entry_ok);
                }
                assert forall|k: int| 0 <= k < 4 implies {
                    (pcs.stage2_pc as nat <= (#[trigger] post.threads[4 * (u / 4) + k]).pc
                        && post.threads[4 * (u / 4) + k].pc <= pcs.arrive_ce_pc as nat && g2.th[4
                        * (u / 4) + k].iter == g2.th[u].iter) ==> g2.th[4 * (u / 4)
                        + k].o_tile[0].p_bf16 == g2.th[u].o_tile[0].p_bf16 && g2.th[4 * (u / 4)
                        + k].o_tile[2].p_bf16 == g2.th[u].o_tile[2].p_bf16 && g2.th[4 * (u / 4)
                        + k].o_tile[0].m_new_ideal == g2.th[u].o_tile[0].m_new_ideal && g2.th[4 * (u
                        / 4) + k].o_tile[2].m_new_ideal == g2.th[u].o_tile[2].m_new_ideal
                } by {
                    reveal(mma_th_s2_inv);
                    reveal(mma_s2_entry_ok);
                    let peer = 4 * (u / 4) + k;
                    assert(pre.threads[peer].pc < ctx.lines().len());
                    if peer == t && pcs.stage2_pc as nat <= post.threads[t].pc && post.threads[t].pc
                        <= pcs.arrive_ce_pc as nat {
                        assert(mma_in_s2(pcs, pre.threads[t].pc));
                    }
                }
                lemma_mma_th_s2_inv_frame(ctx, pre, post, g, g2, u);
            }
        }
    }
}

} // verus!
