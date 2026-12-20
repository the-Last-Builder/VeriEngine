//! Reusable Hopper (`TcBackend::Wgmma`) warpgroup step helpers: `hopper_wg_env`,
//! `lemma_wg_same_iter`, monotone-vclock `tc_inv_smem` preservation, and shared
//! warpgroup CTA/other-WG frame lemmas across Stage-1 and Stage-2.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_spec::*;
use super::plan_types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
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
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, st, g), tc_wgmma_local_inv(ctx, st, g),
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
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, st, g), tc_wgmma_local_inv(ctx, st, g),
        ctx.plan.pcs.loop_hdr_pc as nat <= pc < ctx.plan.pcs.loop_exit_pc as nat,
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] st.threads[128 * wg + lt]).pc == pc,
    ensures
        forall|lt: int| 0 <= lt < 128 ==> g.th[128 * wg + lt].iter == g.th[128 * wg].iter
            && (#[trigger] st.wg_branch_history[128 * wg + lt]) == st.wg_branch_history[128 * wg],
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
    assert forall|lt: int| 0 <= lt < 128 implies
        (#[trigger] g.th[128 * wg + lt]).iter == g.th[leader].iter by {
        touch(st.threads[128 * wg + lt]);
        assert(st.threads[128 * wg + lt].pc == pc);
        let it_l = g.th[128 * wg].iter;
        let it_t = g.th[128 * wg + lt].iter;
        assert(it_t * wgc + tc_wg_sub_epoch(ctx, pc) == it_l * wgc + tc_wg_sub_epoch(ctx, pc));
        assert(it_t == it_l) by (nonlinear_arith)
            requires wgc > 0, it_t * wgc == it_l * wgc;
    }
    assert forall|lt: int| 0 <= lt < 128 implies
        (#[trigger] st.wg_branch_history[leader + lt]) == st.wg_branch_history[leader] by {
        touch(st.threads[leader + lt]);
        touch(g.th[leader + lt]);
    }
}

pub proof fn lemma_wg_other_s2_entry(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, wg2_lt: (int, int))
    requires
        0 <= wg2_lt.0 < ctx.geo().n_wgs as int && 0 <= wg2_lt.1 < 128,
        g2.row_scores == g.row_scores && post.global_ideal == pre.global_ideal,
        forall|u: int| 0 <= u < 128 && (u == wg2_lt.1 || post.threads[128 * wg2_lt.0 + u].pc >= ctx.plan.pcs.stage2_pc)
            ==> (#[trigger] post.threads[128 * wg2_lt.0 + u]) == pre.threads[128 * wg2_lt.0 + u]
            && post.ideal_regs[128 * wg2_lt.0 + u] == pre.ideal_regs[128 * wg2_lt.0 + u]
            && g2.th[128 * wg2_lt.0 + u] == g.th[128 * wg2_lt.0 + u],
        tc_hopper_s2_entry_ok(ctx, pre, g, 128 * wg2_lt.0 + wg2_lt.1),
    ensures
        tc_hopper_s2_entry_ok(ctx, post, g2, 128 * wg2_lt.0 + wg2_lt.1),
{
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
        forall|u: int, si: int| 0 <= u < 128 && 0 <= si < 32
            && post.threads[leader + u].pc >= pcs.stage2_pc as nat
            && post.threads[leader + u].pc < pcs.advance_pc as nat
            && g2.th[leader + u].iter == g2.th[t].iter
            && tc_o_row(ctx, leader + u, si) == row ==> {
            let mi_u = if (si % 4) < 2 { g2.th[leader + u].o_tile[0].m_new_ideal } else { g2.th[leader + u].o_tile[2].m_new_ideal };
            (#[trigger] g2.th[leader + u].p_bf16[si]) == tile.p_bf16[tc_s_col(ctx, leader + u, si)] && mi_u == tile.m_new_ideal
        }
    } by {
        touch(g.th[t].o_tile[oi]);
        assert forall|u: int, si: int| 0 <= u < 128 && 0 <= si < 32
            && post.threads[leader + u].pc >= pcs.stage2_pc as nat
            && post.threads[leader + u].pc < pcs.advance_pc as nat
            && g2.th[leader + u].iter == g2.th[t].iter
            && tc_o_row(ctx, leader + u, si) == tc_o_row(ctx, t, oi) implies {
            let mi_u = if (si % 4) < 2 { g2.th[leader + u].o_tile[0].m_new_ideal } else { g2.th[leader + u].o_tile[2].m_new_ideal };
            (#[trigger] g2.th[leader + u].p_bf16[si]) == g2.th[t].o_tile[oi].p_bf16[tc_s_col(ctx, leader + u, si)]
                && mi_u == g2.th[t].o_tile[oi].m_new_ideal
        } by {
            touch(post.threads[leader + u]);
            touch(g.th[leader + u].p_bf16[si]);
        }
    }
}

pub(super) proof fn lemma_wg_other_pending_eq(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, wg2_mc: (int, nat, bool))
    requires
        0 <= wg2_mc.0 < ctx.geo().n_wgs as int,
        g2.row_scores == g.row_scores,
        wg_pending(post.pending_wgmmas, wg2_mc.0 as nat) == wg_pending(pre.pending_wgmmas, wg2_mc.0 as nat),
        post.next_wgmma_group[wg2_mc.0] == pre.next_wgmma_group[wg2_mc.0],
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] g2.th[128 * wg2_mc.0 + lt]) == g.th[128 * wg2_mc.0 + lt],
    ensures
        tc_hopper_s1_pending_ok(ctx, pre, g, wg2_mc.0, wg2_mc.1, wg2_mc.2)
            ==> tc_hopper_s1_pending_ok(ctx, post, g2, wg2_mc.0, wg2_mc.1, wg2_mc.2),
        tc_hopper_s2_pending_ok(ctx, pre, g, wg2_mc.0, wg2_mc.1, wg2_mc.2)
            ==> tc_hopper_s2_pending_ok(ctx, post, g2, wg2_mc.0, wg2_mc.1, wg2_mc.2),
{
    let wg2 = wg2_mc.0;
    let m = wg2_mc.1;
    let leader = 128 * wg2;
    let wgp = wg_pending(post.pending_wgmmas, wg2 as nat);
    touch(g2.th[leader + 0]);
    if tc_hopper_s1_pending_ok(ctx, pre, g, wg2, m, wg2_mc.2) {
        assert forall|lt: int, si: int| #![trigger g2.th[leader + lt].s1_dots[si]] 0 <= lt < 128 && 0 <= si < 32 implies
            g2.th[leader + lt].s1_dots[si] == g.th[leader + lt].s1_dots[si] by { touch(g2.th[leader + lt]); }
    }
    if tc_hopper_s2_pending_ok(ctx, pre, g, wg2, m, wg2_mc.2) {
        assert forall|pi: int| 0 <= pi < m implies
            forall|lt: int, oi: int| #![trigger (#[trigger] wgp[pi]).result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
                0 <= lt < 128 && 0 <= oi < ctx.geo().o_reg_count() as int ==>
                    g2.th[leader + lt].o_tile[oi] == g.th[leader + lt].o_tile[oi] by {
            touch(wgp[pi]);
            assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] g2.th[leader + lt]) == g.th[leader + lt] by {}
        }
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
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg2 < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g), tc_inv_shapes(ctx, post, g2),
        tc_hopper_wg_ok(ctx, pre, g, wg2),
        g2.slots == g.slots && g2.row_scores == g.row_scores,
        post.global_ideal == pre.global_ideal,
        wg_pending(post.pending_wgmmas, wg2 as nat) == wg_pending(pre.pending_wgmmas, wg2 as nat),
        post.next_wgmma_group[wg2] == pre.next_wgmma_group[wg2],
        post.wgmma_seen_fence[wg2] == pre.wgmma_seen_fence[wg2],
        post.wgmma_unfenced_f[wg2] == pre.wgmma_unfenced_f[wg2],
        post.wgmma_unfenced_r[wg2] == pre.wgmma_unfenced_r[wg2],
        forall|lt: int| 0 <= lt < 128 ==> {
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
        &&& tc_wg_epoch_of(ctx, g2.th[t].iter, pc) == tc_wg_epoch_of(ctx, g2.th[leader].iter, post.threads[leader].pc)
        &&& (pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat ==> tc_s1_desc_regs_ok(ctx, post, g2, t))
        &&& (pc == pcs.arrive_ce_pc as nat ==> {
            let cs = tc_c_slot(ctx.geo().stages as nat, g2.th[t].iter);
            match g2.slots[cs as int] { TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[t].iter && !arrived[t], _ => false }
        })
        &&& (pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat ==> {
            &&& tc_hopper_s2_entry_ok(ctx, post, g2, t)
            &&& (forall|kb: int| 1 <= kb < 4 && pc as int == #[trigger] s2_issue_pc(ctx, kb) ==>
                spec_current_rd(post.threads[t], ctx.plan.lp.da_s->Some_0) == Ok(encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B)))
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
    assert forall|lt: int| 0 <= lt < 128 implies (#[trigger] g2.th[leader + lt]) == g.th[leader + lt] by {
        touch(post.threads[leader + lt]);
    }
    if 2 <= sub <= n_s + 1 { lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg2, (sub - 1) as nat, false)); }
    else if sub == n_s + 2 { lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg2, n_s, true)); }
    else if n_s + 5 <= sub <= n_s + 8 { lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg2, (sub - n_s - 4) as nat, false)); }
    else if sub > n_s + 8 { lemma_wg_other_pending_eq(ctx, pre, post, g, g2, (wg2, 4nat, true)); }
}

/// Preserves `tc_hopper_global_ok` & `tc_hopper_vt_ok` across any Stage-1/Stage-2
/// warpgroup op that keeps `smem*`, `barriers`, `bar_epoch`, `g.vt`, `g.q_phase`, `g.slots`
/// unchanged and keeps `wg` threads outside `[vt_start_pc ..= vt_bar_post_pc]`.
pub proof fn lemma_hopper_wg_global_vt_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    wg_spc: (int, nat),
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= wg_spc.0 < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g), tc_inv_shapes(ctx, post, g2),
        tc_hopper_global_ok(ctx, pre, g), tc_hopper_vt_ok(ctx, pre, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt,
        forall|t: int| 0 <= t < ctx.n_threads() ==>
            g2.th[t].iter == g.th[t].iter && g2.th[t].q_waited == g.th[t].q_waited,
        post.bar_epoch == pre.bar_epoch && post.barriers == pre.barriers,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic == pre.smem_unpublished_generic,
        forall|t: int, u: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int| 0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] post.threads[t]).pc == (if 128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128 {
            wg_spc.1 + 1
        } else {
            pre.threads[t].pc
        }),
        forall|lt: int| 0 <= lt < 128 ==> (#[trigger] pre.threads[128 * wg_spc.0 + lt]).pc == wg_spc.1,
        (s1_fence_pc(ctx) as nat <= wg_spc.1 && (wg_spc.1 < s1_commit_pc(ctx) as nat || (ctx.geo().n_wgs == 2 && wg_spc.1 == s1_commit_pc(ctx) as nat)))
            || (ctx.plan.pcs.stage2_pc as nat <= wg_spc.1 < ctx.plan.lp.wgmma_wait_s2_pc as nat),
    ensures
        tc_hopper_global_ok(ctx, post, g2),
        tc_hopper_vt_ok(ctx, post, g2),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let pcs = ctx.plan.pcs;
    assert(tc_hopper_global_ok(ctx, post, g2)) by {
        assert forall|t: int| 0 <= t < n implies ((#[trigger] post.threads[t]).pc < pcs.loop_exit_pc as nat)
            == (pre.threads[t].pc < pcs.loop_exit_pc as nat) by {
            if 128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128 {
                assert(pre.threads[128 * wg_spc.0 + (t - 128 * wg_spc.0)] == pre.threads[t]);
            }
        }
        if geo.n_wgs == 1 && !(exists|t: int| 0 <= t < n
                && lp.vt_start_pc as nat <= (#[trigger] post.threads[t]).pc <= lp.wgmma_wait_s2_pc as nat) {
            assert(!(exists|t: int| 0 <= t < n
                && lp.vt_start_pc as nat <= (#[trigger] pre.threads[t]).pc <= lp.wgmma_wait_s2_pc as nat)) by {
                assert forall|t: int| 0 <= t < n implies !(lp.vt_start_pc as nat <= (#[trigger] pre.threads[t]).pc <= lp.wgmma_wait_s2_pc as nat) by {
                    assert(post.threads[t] == post.threads[t]);
                    if 128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128 {
                        assert(pre.threads[128 * wg_spc.0 + (t - 128 * wg_spc.0)] == pre.threads[t]);
                    }
                }
            }
            assert forall|t: int, a: int| 0 <= t < n && ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128 implies
                #[trigger] smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, a, false) by {
                assert(smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, false));
                if pre.smem_tma_sync.dom().contains(a) {
                    assert(pre.tma_acquired[t].dom().contains(pre.smem_tma_sync[a].0) || !pre.tma_acquired[t].dom().contains(pre.smem_tma_sync[a].0));
                }
            }
        }
    }
    assert(tc_hopper_vt_ok(ctx, post, g2)) by {
        touch(pre.threads[0]);
        touch(post.threads[0]);
        touch(pre.threads[128 * wg_spc.0 + 0]);
        assert(!(lp.vt_start_pc as nat <= pre.threads[0].pc <= lp.vt_bar_post_pc as nat));
        assert forall|t: int| 0 <= t < n implies
            (lp.vt_start_pc as nat <= (#[trigger] post.threads[t]).pc <= lp.vt_bar_post_pc as nat)
                == (lp.vt_start_pc as nat <= pre.threads[t].pc <= lp.vt_bar_post_pc as nat)
            && ((lp.vt_bar_post_pc as nat) < post.threads[t].pc < pcs.loop_exit_pc as nat)
                == ((lp.vt_bar_post_pc as nat) < pre.threads[t].pc < pcs.loop_exit_pc as nat)
            && g2.th[t].iter == g.th[t].iter by {
            touch(pre.threads[t]);
            touch(g2.th[t]);
            if 128 * wg_spc.0 <= t < 128 * wg_spc.0 + 128 {
                touch(pre.threads[128 * wg_spc.0 + (t - 128 * wg_spc.0)]);
            }
        }
    }
}

/// Transfers `tc_inv_smem` across a `V_T` phase reset (`s1_commit` for `n_wgs == 1` or
/// `vt_bar_pre` for `n_wgs == 2`) given `tc_inv_smem(ctx, pre, g)` and full `V_T` writability.
pub proof fn lemma_hopper_smem_vt_reset(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g), cta_state_shapes(post, ctx.n_threads()),
        tc_inv_smem(ctx, pre, g),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi,
        !g2.vt.ready && g2.vt.warps_done.len() == ctx.n_threads() / 32,
        forall|gw: int| 0 <= gw < (ctx.n_threads() / 32) as int ==> g2.vt.warps_done[gw] == 0nat,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            && post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync
            && post.smem_unpublished_generic == pre.smem_unpublished_generic
            && post.pending_loads == pre.pending_loads && post.barriers == pre.barriers
            && post.barrier_phase_vclock == pre.barrier_phase_vclock,
        forall|t: int, u: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int| 0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
        forall|t: int, a: int| 0 <= t < ctx.n_threads() && ctx.vt_base() <= a < ctx.vt_base() + (ctx.geo().feat_dim as int) * 128 ==>
            #[trigger] smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, a, false),
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(tc_swz_half_addr);
    hide(smem_byte_readable);
    hide(smem_byte_writable);
    let mid = CtaState { threads: pre.threads, ..post };
    assert(cta_state_shapes(mid, ctx.n_threads())) by { reveal(tc_inv_shapes); }
    lemma_hopper_vclock_mono_smem(ctx, pre, mid, g);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_smem_parts(ctx, mid, g);
    lemma_smem_parts(ctx, post, g2);
    let geo = ctx.geo();
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies
        spec_smem_write_observed(post, post.smem_unpublished_generic[a] as int, a) by {
        reveal(spec_smem_write_observed);
        assert(mid.smem_unpublished_generic.dom().contains(a));
    }
    lemma_hopper_qkv_mono(ctx, pre, post, g);
    assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
        0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(ctx, post, g2, d, j) by {
        lemma_vt_cell_in_span(ctx, d, j);
        let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
        let gw = (d / 16) / tc_vt_spw(geo);
        assert forall|lane: int| 0 <= lane < 32 implies
            smem_byte_writable(#[trigger] post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys, false)
            && smem_byte_writable(post.vclock[32 * gw + lane], post.tma_acquired[32 * gw + lane], post, phys + 1, false) by {
            let t = 32 * gw + lane;
            assert(0 <= t < ctx.n_threads() && smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, phys, false)
                && smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, phys + 1, false));
        }
    }
}

} // verus!
