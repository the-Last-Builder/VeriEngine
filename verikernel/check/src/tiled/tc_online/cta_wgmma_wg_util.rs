//! Reusable Hopper (`TcBackend::Wgmma`) warpgroup step helpers: `hopper_wg_env`,
//! `lemma_wg_same_iter`, monotone-vclock `tc_inv_smem` preservation, and shared
//! warpgroup CTA/other-WG frame lemmas across Stage-1 and Stage-2.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s2_pending::*;
pub use super::cta_wgmma_wg_frame::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::exponential_weighted::*;
use vstd::prelude::*;
verus! {

/// Bundled `WgModelEnv` for a `TcCtaCtx`.
pub open spec fn hopper_wg_env(ctx: TcCtaCtx) -> WgModelEnv {
    WgModelEnv {
        l: ctx.l,
        svc: ctx.svc,
        c: ctx.c,
        place: ctx.place(),
        lines: ctx.lines(),
        n: ctx.n_threads(),
    }
}

/// Any thread past `bar0_pc` implies thread 0 is past `bar0_pc` via shared `bar_epoch`.
pub proof fn lemma_hopper_past_bar0(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
        st.threads[t].pc > ctx.plan.pcs.bar0_pc as nat,
    ensures
        st.threads[0].pc > ctx.plan.pcs.bar0_pc as nat,
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_wgmma_local_inv);
    touch((st.threads[0], st.threads[t], st.bar_epoch[t]));
    assert(st.bar_epoch[t] == st.bar_epoch[0] && st.bar_epoch[t] >= 1);
}

/// All 128 threads of warpgroup `wg` at the same loop PC share `iter` and `wg_branch_history`.
pub proof fn lemma_wg_same_iter(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, wg: int, pc: nat)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, st, g),
        tc_wgmma_local_inv(ctx, st, g),
        ctx.plan.pcs.loop_hdr_pc as nat <= pc < ctx.plan.pcs.loop_exit_pc as nat,
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] st.threads[128 * wg + lt]).pc == pc,
    ensures
        forall|lt: int|
            0 <= lt < 128 ==> g.th[128 * wg + lt].iter == g.th[128 * wg].iter && (
            #[trigger] st.wg_branch_history[128 * wg + lt]) == st.wg_branch_history[128 * wg],
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_wgmma_local_inv);
    let leader = 128 * wg;
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    assert(tc_hopper_wg_ok(ctx, st, g, wg));
    touch(st.threads[leader + 0]);
    assert(st.threads[leader].pc == pc);
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] g.th[128 * wg + lt]).iter
        == g.th[leader].iter by {
        touch(st.threads[128 * wg + lt]);
        assert(st.threads[128 * wg + lt].pc == pc);
        let it_l = g.th[128 * wg].iter;
        let it_t = g.th[128 * wg + lt].iter;
        assert(it_t * wgc + tc_wg_sub_epoch(ctx, pc) == it_l * wgc + tc_wg_sub_epoch(ctx, pc));
        assert(it_t == it_l) by (nonlinear_arith)
            requires
                wgc > 0,
                it_t * wgc == it_l * wgc,
        ;
    }
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] st.wg_branch_history[leader + lt])
        == st.wg_branch_history[leader] by {
        touch(st.threads[leader + lt]);
        touch(g.th[leader + lt]);
    }
}

pub proof fn lemma_wg_other_s2_entry(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wg2_lt: (int, int),
)
    requires
        0 <= wg2_lt.0 < ctx.geo().n_wgs as int && 0 <= wg2_lt.1 < 128,
        g2.row_scores == g.row_scores && post.global_ideal == pre.global_ideal,
        forall|u: int|
            0 <= u < 128 && (u == wg2_lt.1 || post.threads[128 * wg2_lt.0 + u].pc
                >= ctx.plan.pcs.stage2_pc) ==> (#[trigger] post.threads[128 * wg2_lt.0 + u])
                == pre.threads[128 * wg2_lt.0 + u] && post.ideal_regs[128 * wg2_lt.0 + u]
                == pre.ideal_regs[128 * wg2_lt.0 + u] && g2.th[128 * wg2_lt.0 + u] == g.th[128
                * wg2_lt.0 + u],
        tc_hopper_s2_entry_ok(ctx, pre, g, 128 * wg2_lt.0 + wg2_lt.1),
    ensures
        tc_hopper_s2_entry_ok(ctx, post, g2, 128 * wg2_lt.0 + wg2_lt.1),
{
    hide(TcCtaCtx::row_vecs);
    hide(tc_o_row);
    hide(tc_o_col);
    hide(tc_s_col);
    hide(Samples::fold);
    reveal(tc_hopper_s2_entry_ok);
    let wg2 = wg2_lt.0;
    let leader = 128 * wg2;
    let t = leader + wg2_lt.1;
    assert(ctx.t_wg(t) == wg2);
    let pcs = ctx.plan.pcs;
    touch(post.threads[leader + wg2_lt.1]);
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() as int implies {
        let row = tc_o_row(ctx, t, oi);
        let tile = #[trigger] g2.th[t].o_tile[oi];
        forall|u: int, si: int|
            0 <= u < 128 && 0 <= si < 32 && post.threads[leader + u].pc >= pcs.stage2_pc as nat
                && post.threads[leader + u].pc < pcs.advance_pc as nat && g2.th[leader + u].iter
                == g2.th[t].iter && tc_o_row(ctx, leader + u, si) == row ==> {
                let mi_u = if (si % 4) < 2 {
                    g2.th[leader + u].o_tile[0].m_new_ideal
                } else {
                    g2.th[leader + u].o_tile[2].m_new_ideal
                };
                (#[trigger] g2.th[leader + u].p_bf16[si]) == tile.p_bf16[tc_s_col(
                    ctx,
                    leader + u,
                    si,
                )] && mi_u == tile.m_new_ideal
            }
    } by {
        touch(g.th[t].o_tile[oi]);
        assert forall|u: int, si: int|
            0 <= u < 128 && 0 <= si < 32 && post.threads[leader + u].pc >= pcs.stage2_pc as nat
                && post.threads[leader + u].pc < pcs.advance_pc as nat && g2.th[leader + u].iter
                == g2.th[t].iter && tc_o_row(ctx, leader + u, si) == tc_o_row(ctx, t, oi) implies {
            let mi_u = if (si % 4) < 2 {
                g2.th[leader + u].o_tile[0].m_new_ideal
            } else {
                g2.th[leader + u].o_tile[2].m_new_ideal
            };
            (#[trigger] g2.th[leader + u].p_bf16[si]) == g2.th[t].o_tile[oi].p_bf16[tc_s_col(
                ctx,
                leader + u,
                si,
            )] && mi_u == g2.th[t].o_tile[oi].m_new_ideal
        } by {
            touch(post.threads[leader + u]);
            touch(g.th[leader + u].p_bf16[si]);
        }
    }
}

pub(super) proof fn lemma_wg_other_pending_eq(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wg2_mc: (int, nat, bool),
)
    requires
        0 <= wg2_mc.0 < ctx.geo().n_wgs as int,
        g2.row_scores == g.row_scores,
        wg_pending(post.pending_wgmmas, wg2_mc.0 as nat) == wg_pending(
            pre.pending_wgmmas,
            wg2_mc.0 as nat,
        ),
        post.next_wgmma_group[wg2_mc.0] == pre.next_wgmma_group[wg2_mc.0],
        forall|lt: int|
            0 <= lt < 128 ==> (#[trigger] g2.th[128 * wg2_mc.0 + lt]) == g.th[128 * wg2_mc.0 + lt],
    ensures
        tc_hopper_s1_pending_ok(ctx, pre, g, wg2_mc.0, wg2_mc.1, wg2_mc.2)
            ==> tc_hopper_s1_pending_ok(ctx, post, g2, wg2_mc.0, wg2_mc.1, wg2_mc.2),
        tc_hopper_s2_pending_ok(ctx, pre, g, wg2_mc.0, wg2_mc.1, wg2_mc.2)
            ==> tc_hopper_s2_pending_ok(ctx, post, g2, wg2_mc.0, wg2_mc.1, wg2_mc.2),
{
    hide(tc_hopper_s2_pending_ok);
    let wg2 = wg2_mc.0;
    let m = wg2_mc.1;
    let leader = 128 * wg2;
    touch(g2.th[leader + 0]);
    if tc_hopper_s1_pending_ok(ctx, pre, g, wg2, m, wg2_mc.2) {
        assert forall|lt: int, si: int|
            #![trigger g2.th[leader + lt].s1_dots[si]]
            0 <= lt < 128 && 0 <= si < 32 implies g2.th[leader + lt].s1_dots[si] == g.th[leader
            + lt].s1_dots[si] by {
            touch(g2.th[leader + lt]);
        }
    }
    if tc_hopper_s2_pending_ok(ctx, pre, g, wg2, m, wg2_mc.2) {
        lemma_s2_pending_frame(ctx, pre, post, g, g2, (wg2, m, wg2_mc.2, false));
    }
}

/// Preserves `tc_hopper_wg_ok(..., wg2)` for an unaffected warpgroup `wg2 != wg`.
pub proof fn lemma_hopper_wg_other_preserved(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wg2: int,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg2 < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g),
        tc_inv_shapes(ctx, post, g2),
        tc_hopper_wg_ok(ctx, pre, g, wg2),
        g2.slots == g.slots && g2.row_scores == g.row_scores,
        post.global_ideal == pre.global_ideal,
        wg_pending(post.pending_wgmmas, wg2 as nat) == wg_pending(pre.pending_wgmmas, wg2 as nat),
        post.next_wgmma_group[wg2] == pre.next_wgmma_group[wg2],
        post.wgmma_seen_fence[wg2] == pre.wgmma_seen_fence[wg2],
        post.wgmma_unfenced_f[wg2] == pre.wgmma_unfenced_f[wg2],
        post.wgmma_unfenced_r[wg2] == pre.wgmma_unfenced_r[wg2],
        forall|lt: int|
            0 <= lt < 128 ==> {
                (#[trigger] post.threads[128 * wg2 + lt]) == pre.threads[128 * wg2 + lt]
                    && post.ideal_regs[128 * wg2 + lt] == pre.ideal_regs[128 * wg2 + lt]
                    && g2.th[128 * wg2 + lt] == g.th[128 * wg2 + lt]
            },
    ensures
        tc_hopper_wg_ok(ctx, post, g2, wg2),
{
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s1_pending_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    let leader = 128 * wg2;
    let pcs = ctx.plan.pcs;
    touch(post.threads[leader + 0]);
    touch(pre.threads[leader + 0]);
    assert forall|lt: int| #![trigger post.threads[leader + lt]] 0 <= lt < 128 implies {
        let t = leader + lt;
        let pc = post.threads[t].pc;
        &&& tc_wg_epoch_of(ctx, g2.th[t].iter, pc) == tc_wg_epoch_of(
            ctx,
            g2.th[leader].iter,
            post.threads[leader].pc,
        )
        &&& (pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat ==> tc_s1_desc_regs_ok(
            ctx,
            post,
            g2,
            t,
        ))
        &&& (pc == pcs.arrive_ce_pc as nat ==> {
            let cs = tc_c_slot(ctx.geo().stages as nat, g2.th[t].iter);
            match g2.slots[cs as int] {
                TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[t].iter
                    && !arrived[t],
                _ => false,
            }
        })
        &&& (pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat ==> {
            &&& tc_hopper_s2_entry_ok(ctx, post, g2, t)
            &&& (forall|kb: int|
                1 <= kb < 4 && pc as int == #[trigger] s2_issue_pc(ctx, kb) ==> spec_current_rd(
                    post.threads[t],
                    ctx.plan.lp.da_s->Some_0,
                ) == Ok(
                    encode_general_wgmma_desc(
                        ctx.vt_base() + 32 * kb,
                        16,
                        1024,
                        SwizzleKind::Xor128B,
                    ),
                ))
        })
    } by {
        let t = leader + lt;
        touch(pre.threads[leader + lt]);
        if pcs.stage1_pc as nat <= post.threads[t].pc <= s1_commit_pc(ctx) as nat {
            super::cta_wgmma_s1_desc::lemma_s1_desc_regs_eq(ctx, pre, post, g, g2, t);
        }
        if pcs.stage2_pc as nat <= post.threads[t].pc < pcs.advance_pc as nat {
            lemma_wg_other_s2_entry(ctx, pre, post, g, g2, (wg2, lt));
        }
    }
    let n_s = (4 * ctx.geo().d_halves) as nat;
    let wgc = tc_wgmma_ops_per_iter(ctx.geo());
    let ep_l = tc_wg_epoch_of(ctx, g2.th[leader].iter, post.threads[leader].pc);
    let sub = ep_l % wgc;
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] g2.th[leader + lt]) == g.th[leader
        + lt] by {
        touch(post.threads[leader + lt]);
    }
    if 2 <= sub <= n_s + 1 {
        lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg2, (sub - 1) as nat, false));
    } else if sub == n_s + 2 {
        lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg2, n_s, true));
    } else if n_s + 5 <= sub <= n_s + 8 {
        lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg2, (sub - n_s - 4) as nat, false));
    } else if sub > n_s + 8 {
        lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg2, 4nat, true));
    }
}

} // verus!
