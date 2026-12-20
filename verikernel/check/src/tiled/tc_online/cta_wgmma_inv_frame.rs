//! Non-Hopper frame preservation lemma `lemma_wgmma_local_frame` for
//! `tc_wgmma_local_inv(ctx, st, g)`.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_clocks::*;
use super::cta_wgmma_geo::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_spec::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Bundled non-Hopper frame transition hypotheses for `lemma_wgmma_local_frame`.
#[verifier::opaque]
pub open spec fn wgmma_frame_hyps(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    &&& (forall|t: int| 0 <= t < n ==> {
        let pc1 = pre.threads[t].pc;
        let pc2 = (#[trigger] post.threads[t]).pc;
        if pc2 != pc1 || g2.th[t].iter != g.th[t].iter {
            &&& !hopper_pc(ctx, pc1)
            &&& (!hopper_pc(ctx, pc2) || pc2 == pcs.stage1_pc as nat || pc2 == pcs.stage2_pc as nat)
            &&& g2.th[t].iter >= g.th[t].iter
            &&& (pc1 >= pcs.loop_exit_pc as nat ==> pc2 >= pcs.loop_exit_pc as nat)
            &&& (pc2 < pcs.loop_exit_pc as nat && pc2 > lp.vt_bar_post_pc as nat
                ==> g2.th[t].iter == g.th[t].iter && pc1 < pcs.loop_exit_pc as nat && pc1 > lp.vt_bar_post_pc as nat)
            &&& (pc1 >= lp.vt_start_pc as nat && pc1 <= lp.wgmma_wait_s2_pc as nat
                ==> pc2 >= lp.vt_start_pc as nat && pc2 <= lp.wgmma_wait_s2_pc as nat)
            &&& tc_wg_epoch_of(ctx, g2.th[t].iter, pc2) == tc_wg_epoch_of(ctx, g.th[t].iter, pc1)
            &&& (pc2 == pcs.stage2_pc as nat ==> tc_hopper_s2_entry_ok(ctx, post, g2, t))
        } else if hopper_pc(ctx, pc1) || pc1 == pcs.scale_pc as nat {
            &&& post.threads[t] == pre.threads[t]
            &&& post.ideal_regs[t] == pre.ideal_regs[t]
            &&& post.packed_regs[t] == pre.packed_regs[t]
            &&& g2.th[t].s1_dots == g.th[t].s1_dots && g2.th[t].p_bf16 == g.th[t].p_bf16
            &&& g2.th[t].o_tile == g.th[t].o_tile && g2.th[t].o_acc == g.th[t].o_acc
        } else {
            true
        }
    })
    &&& (forall|t1: int, t2: int, oi: int, si: int|
        #![trigger g2.th[t1].p_bf16[si], g2.th[t2].o_tile[oi]]
        0 <= t1 < n && 0 <= t2 < n && t1 / 128 == t2 / 128
            && 0 <= oi < geo.o_reg_count() as int && 0 <= si < 32
            && post.threads[t1].pc == pcs.stage2_pc as nat && post.threads[t2].pc == pcs.stage2_pc as nat
            && g2.th[t1].iter == g2.th[t2].iter && tc_o_row(ctx, t1, si) == tc_o_row(ctx, t2, oi)
            ==> {
                let mi1 = if (si % 4) < 2 { g2.th[t1].o_tile[0].m_new_ideal } else { g2.th[t1].o_tile[2].m_new_ideal };
                g2.th[t1].p_bf16[si] == g2.th[t2].o_tile[oi].p_bf16[tc_s_col(ctx, t1, si)] && mi1 == g2.th[t2].o_tile[oi].m_new_ideal
            })
    &&& (forall|t: int| 0 <= t < n ==> (#[trigger] post.bar_epoch[t]) == post.bar_epoch[0])
    &&& g2.row_scores == g.row_scores && g2.vt == g.vt
    &&& post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group
    &&& post.wgmma_seen_fence == pre.wgmma_seen_fence && post.wgmma_unfenced_f == pre.wgmma_unfenced_f
        && post.wgmma_unfenced_r == pre.wgmma_unfenced_r
    &&& tc_hopper_vclock_wf(ctx, post)
    &&& hopper_phase_clocks(post, n)
    &&& (forall|t: int, u: int| 0 <= t < n && 0 <= u < n ==> post.vclock[t][u] >= pre.vclock[t][u])
    &&& (forall|t: int, mb: int| 0 <= t < n && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
        post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb])
    &&& (forall|a: int| ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128 ==> {
        &&& #[trigger] post.smem.get(a) == pre.smem.get(a)
        &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
        &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
        &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
        &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
        &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
    })
    &&& (forall|si: nat| si < geo.stages ==> {
        &&& (g.slots[si as int] is Readable ==> g2.slots[si as int] == g.slots[si as int])
        &&& (match #[trigger] g2.slots[si as int] {
            TcSlotPhase::Readable { .. } => post.barriers[ctx.empty_bar_addr(si)].observed,
            _ => true,
        })
    })
    &&& ((exists|t: int| 0 <= t < n && (#[trigger] post.threads[t]).pc < pcs.loop_exit_pc as nat
        && g2.th[t].q_waited) ==> g2.q_phase is Ready)
}

proof fn lemma_frame_global_ok(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g) && tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_hopper_global_ok(ctx, pre, g),
        wgmma_frame_hyps(ctx, pre, post, g, g2),
    ensures
        tc_hopper_global_ok(ctx, post, g2),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_hopper_arena_disjoint(ctx);
    lemma_hopper_bars_disjoint_arena(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_barriers);
    reveal(wgmma_frame_hyps);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let vt0 = lp.vt_start_pc as nat;
    assert forall|a: int| ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128 implies
        !#[trigger] post.smem_tma_sync.dom().contains(a) by { let _ = post.smem.get(a); }
    if geo.n_wgs == 1 && !(exists|t: int| 0 <= t < n && vt0 <= (#[trigger] post.threads[t]).pc <= lp.wgmma_wait_s2_pc as nat) {
        assert(!(exists|t: int| 0 <= t < n && vt0 <= (#[trigger] pre.threads[t]).pc <= lp.wgmma_wait_s2_pc as nat)) by {
            if exists|t: int| 0 <= t < n && vt0 <= (#[trigger] pre.threads[t]).pc <= lp.wgmma_wait_s2_pc as nat {
                let t = choose|t: int| 0 <= t < n && vt0 <= (#[trigger] pre.threads[t]).pc <= lp.wgmma_wait_s2_pc as nat;
                let _ = post.threads[t];
            }
        }
        assert forall|t: int, a: int|
            0 <= t < n && ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128 implies
            #[trigger] smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, a, false) by {
            assert(smem_byte_writable(pre.vclock[t], pre.tma_acquired[t], pre, a, false));
            assert forall|mb: int| #[trigger] post.barriers.dom().contains(mb) implies !(mb <= a < mb + 8) by {
                if mb != ctx.q_bar_addr() {
                    let si = choose|si: nat| si < geo.stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(si));
                    let _ = ctx.full_bar_addr(si);
                }
            }
            let _ = post.smem.get(a);
        }
    }
}

pub(super) proof fn lemma_frame_vt_unpub_cell(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, cell: (int, int),
)
    requires
        0 <= cell.0 < ctx.geo().feat_dim as int && 0 <= cell.1 < 64,
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()),
        g2.vt == g.vt && g.vt.fenced.len() == ctx.n_threads() && g.vt.warps_done.len() == ctx.n_threads() / 32,
        (ctx.geo().n_wgs == 1 || ctx.geo().n_wgs == 2) && ctx.n_threads() == 128 * ctx.geo().n_wgs,
        (ctx.geo().feat_dim == 64 || ctx.geo().feat_dim == 128) && !(ctx.geo().n_wgs == 2 && ctx.geo().feat_dim == 64),
        tc_hopper_vt_ok(ctx, pre, g),
        ctx.plan.lp.vt_start_pc as nat <= pre.threads[0].pc <= ctx.plan.lp.vt_bar_post_pc as nat,
        forall|t: int, u: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u] >= pre.vclock[t][u],
        ({
            let phys = tc_swz_half_addr(ctx.vt_base(), cell.0, cell.1);
            &&& post.smem_last_write.get(phys) == pre.smem_last_write.get(phys)
            &&& post.smem_last_write.get(phys + 1) == pre.smem_last_write.get(phys + 1)
            &&& post.smem_unpublished_generic.get(phys) == pre.smem_unpublished_generic.get(phys)
            &&& post.smem_unpublished_generic.get(phys + 1) == pre.smem_unpublished_generic.get(phys + 1)
        }),
    ensures
        vt_unpub_cell_ok(ctx, post, g2, cell.0, cell.1),
{
    reveal(spec_smem_write_observed);
    let phys = tc_swz_half_addr(ctx.vt_base(), cell.0, cell.1);
    let strip = cell.0 / 16;
    let spw = tc_vt_spw(ctx.geo());
    let gw = strip / spw;
    let step_ord = (strip % spw) * 4 + (cell.1 / 16);
    assert(0 <= gw < ctx.n_threads() / 32 && vt_unpub_cell_ok(ctx, pre, g, cell.0, cell.1));
    let any_fenced = exists|l: int| 0 <= l < 32 && #[trigger] g.vt.fenced[32 * gw + l];
    if step_ord < g.vt.warps_done[gw] as int && !any_fenced {
        if post.smem_unpublished_generic.dom().contains(phys) {
            assert forall|l: int| 0 <= l < 32 implies #[trigger] spec_smem_write_observed(post, 32 * gw + l, phys) by {
                assert(spec_smem_write_observed(pre, 32 * gw + l, phys));
                if pre.smem_last_write.dom().contains(phys) {
                    let w = pre.smem_last_write[phys].0 as int;
                    assert(0 <= 32 * gw + l < ctx.n_threads() && 0 <= w < ctx.n_threads()
                        && post.vclock[32 * gw + l][w] >= pre.vclock[32 * gw + l][w]);
                }
            }
        }
        if post.smem_unpublished_generic.dom().contains(phys + 1) {
            assert forall|l: int| 0 <= l < 32 implies #[trigger] spec_smem_write_observed(post, 32 * gw + l, phys + 1) by {
                assert(spec_smem_write_observed(pre, 32 * gw + l, phys + 1));
                if pre.smem_last_write.dom().contains(phys + 1) {
                    let w = pre.smem_last_write[phys + 1].0 as int;
                    assert(0 <= 32 * gw + l < ctx.n_threads() && 0 <= w < ctx.n_threads()
                        && post.vclock[32 * gw + l][w] >= pre.vclock[32 * gw + l][w]);
                }
            }
        }
    }
}

proof fn lemma_frame_vt_ok(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_inv_shapes(ctx, pre, g) && tc_inv_shapes(ctx, post, g2),
        tc_hopper_vt_ok(ctx, pre, g),
        wgmma_frame_hyps(ctx, pre, post, g, g2),
    ensures
        tc_hopper_vt_ok(ctx, post, g2),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(wgmma_frame_hyps);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let vt0 = ctx.plan.lp.vt_start_pc as nat;
    let vtb = ctx.plan.lp.vt_bar_post_pc as nat;
    let in_vt_pre = vt0 <= pre.threads[0].pc <= vtb;
    assert forall|t: int| 0 <= t < n implies (vt0 <= (#[trigger] post.threads[t]).pc <= vtb) == in_vt_pre by {
        let _ = pre.threads[t];
    }
    if in_vt_pre {
        assert(post.threads =~= pre.threads && post.packed_regs =~= pre.packed_regs) by {
            assert forall|t: int| 0 <= t < n implies post.threads[t] == pre.threads[t]
                && post.packed_regs[t] == pre.packed_regs[t] by {
                let _ = (pre.threads[t], post.threads[t]);
                assert(hopper_pc(ctx, pre.threads[t].pc));
            }
        }
        assert forall|t: int| 0 <= t < n implies (#[trigger] g2.th[t]).iter == g.th[t].iter by {
            let _ = (pre.threads[t], post.threads[t]);
            assert(hopper_pc(ctx, pre.threads[t].pc));
        }
        assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies vt_unpub_cell_ok(ctx, post, g2, d, j) by {
            lemma_vt_cell_in_span(ctx, d, j);
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let _ = (post.smem.get(phys), post.smem.get(phys + 1));
            lemma_frame_vt_unpub_cell(ctx, pre, post, g, g2, (d, j));
        }
        assert forall|gw: int| #![trigger g2.vt.warps_done[gw]] 0 <= gw < (n / 32) as int implies {
            let wep = tc_vt_warp_epoch_of(ctx, post.threads[32 * gw].pc);
            let done = g2.vt.warps_done[gw];
            &&& done <= (4 * tc_vt_spw(geo)) as nat
            &&& (wep == 2 * done || (done < (4 * tc_vt_spw(geo)) as nat && wep == 2 * done + 1))
            &&& (forall|l: int| 0 <= l < 32 ==> tc_vt_warp_epoch_of(ctx, (#[trigger] post.threads[32 * gw + l]).pc) == wep)
            &&& (forall|s_loc: int, j: int|
                0 <= s_loc < tc_vt_spw(geo) && 0 <= j < 4 && wep == (2 * (s_loc * 4 + j) + 1) as nat ==>
                    #[trigger] tc_vt_loaded_tile_ok(ctx, post, g2, gw, s_loc, j))
        } by {
            let _ = g.vt.warps_done[gw];
            assert forall|s_loc: int, j: int|
                0 <= s_loc < tc_vt_spw(geo) && 0 <= j < 4
                    && tc_vt_warp_epoch_of(ctx, post.threads[32 * gw].pc) == (2 * (s_loc * 4 + j) + 1) as nat
                implies #[trigger] tc_vt_loaded_tile_ok(ctx, post, g2, gw, s_loc, j) by {
                assert(tc_vt_loaded_tile_ok(ctx, pre, g, gw, s_loc, j));
            }
        }
    } else {
        assert forall|a: int| ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128 implies
            !#[trigger] post.smem_unpublished_generic.dom().contains(a) by { let _ = post.smem.get(a); }
        assert forall|t: int| 0 <= t < n && vtb < (#[trigger] post.threads[t]).pc < pcs.loop_exit_pc as nat
            implies g2.vt.ready && g2.vt.iter == g2.th[t].iter by { let _ = pre.threads[t]; }
    }
}

proof fn lemma_frame_s2_entry_one(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, t: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= t < ctx.n_threads(),
        tc_inv_shapes(ctx, pre, g) && tc_inv_shapes(ctx, post, g2),
        tc_hopper_wg_ok(ctx, pre, g, t / 128),
        wgmma_frame_hyps(ctx, pre, post, g, g2),
        ctx.plan.pcs.stage2_pc as nat <= post.threads[t].pc < ctx.plan.pcs.advance_pc as nat,
        post.threads[t].pc == pre.threads[t].pc && g2.th[t].iter == g.th[t].iter,
    ensures
        tc_hopper_s2_entry_ok(ctx, post, g2, t),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(wgmma_frame_hyps);
    let wg = t / 128;
    let leader = 128 * wg;
    let lt = t - leader;
    let pcs = ctx.plan.pcs;
    let n_s = (4 * ctx.geo().d_halves) as nat;
    let _ = (pre.threads[leader + lt], post.threads[t]);
    assert(tc_hopper_s2_entry_ok(ctx, pre, g, t));
    reveal(tc_hopper_s2_entry_ok);
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() as int implies {
        let row = tc_o_row(ctx, t, oi);
        let tile = #[trigger] g2.th[t].o_tile[oi];
        forall|u: int, si: int|
            0 <= u < 128 && 0 <= si < 32
                && pcs.stage2_pc as nat <= post.threads[leader + u].pc < pcs.advance_pc as nat
                && g2.th[leader + u].iter == g2.th[t].iter && tc_o_row(ctx, leader + u, si) == row ==> {
                let mi_u = if (si % 4) < 2 { g2.th[leader + u].o_tile[0].m_new_ideal } else { g2.th[leader + u].o_tile[2].m_new_ideal };
                (#[trigger] g2.th[leader + u].p_bf16[si]) == tile.p_bf16[tc_s_col(ctx, leader + u, si)] && mi_u == tile.m_new_ideal
            }
    } by {
        let _ = g.th[t].o_tile[oi];
        assert forall|u: int, si: int|
            0 <= u < 128 && 0 <= si < 32
                && pcs.stage2_pc as nat <= post.threads[leader + u].pc < pcs.advance_pc as nat
                && g2.th[leader + u].iter == g2.th[t].iter && tc_o_row(ctx, leader + u, si) == tc_o_row(ctx, t, oi) implies {
                let mi_u = if (si % 4) < 2 { g2.th[leader + u].o_tile[0].m_new_ideal } else { g2.th[leader + u].o_tile[2].m_new_ideal };
                (#[trigger] g2.th[leader + u].p_bf16[si]) == g2.th[t].o_tile[oi].p_bf16[tc_s_col(ctx, leader + u, si)]
                    && mi_u == g2.th[t].o_tile[oi].m_new_ideal
            } by {
            let _ = (pre.threads[leader + u], post.threads[leader + u]);
            if post.threads[leader + u].pc != pre.threads[leader + u].pc || g2.th[leader + u].iter != g.th[leader + u].iter {
                assert(post.threads[leader + u].pc == pcs.stage2_pc as nat && tc_wg_sub_epoch(ctx, post.threads[t].pc) == n_s + 3);
                let _ = (g2.th[leader + u].p_bf16[si], g2.th[t].o_tile[oi]);
            } else {
                let _ = g.th[leader + u].p_bf16[si];
            }
        }
    }
}

proof fn lemma_frame_wg_s1_pending(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, cfg: (int, nat, bool),
)
    requires
        0 <= cfg.0 < ctx.geo().n_wgs as int && ctx.n_threads() == 128 * ctx.geo().n_wgs,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        tc_hopper_s1_pending_ok(ctx, pre, g, cfg.0, cfg.1, cfg.2),
        forall|lt: int| #![trigger g2.th[128 * cfg.0 + lt]] 0 <= lt < 128 ==> {
            let t = 128 * cfg.0 + lt;
            g2.th[t].iter == g.th[t].iter && g2.th[t].s1_dots == g.th[t].s1_dots
        },
    ensures
        tc_hopper_s1_pending_ok(ctx, post, g2, cfg.0, cfg.1, cfg.2),
{
    let leader = 128 * cfg.0;
    let _ = g2.th[leader + 0];
    assert forall|lt: int, si: int| #![trigger g2.th[leader + lt].s1_dots[si]] 0 <= lt < 128 && 0 <= si < 32 implies {
        let _ = g.th[leader + lt].s1_dots[si];
        g2.th[leader + lt].s1_dots[si] == g.th[leader + lt].s1_dots[si]
    } by { let _ = (g2.th[leader + lt], g.th[leader + lt].s1_dots[si]); }
}

proof fn lemma_frame_wg_s2_pending(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, cfg: (int, nat, bool),
)
    requires
        0 <= cfg.0 < ctx.geo().n_wgs as int && ctx.n_threads() == 128 * ctx.geo().n_wgs,
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads() && g2.row_scores == g.row_scores,
        post.pending_wgmmas == pre.pending_wgmmas && post.next_wgmma_group == pre.next_wgmma_group,
        tc_hopper_s2_pending_ok(ctx, pre, g, cfg.0, cfg.1, cfg.2),
        forall|lt: int| #![trigger g2.th[128 * cfg.0 + lt]] 0 <= lt < 128 ==> g2.th[128 * cfg.0 + lt].o_tile == g.th[128 * cfg.0 + lt].o_tile,
    ensures
        tc_hopper_s2_pending_ok(ctx, post, g2, cfg.0, cfg.1, cfg.2),
{
    let leader = 128 * cfg.0;
    let wgp = wg_pending(post.pending_wgmmas, cfg.0 as nat);
    assert forall|pi: int| 0 <= pi < cfg.1 implies {
        let pw = #[trigger] wgp[pi];
        forall|lt: int, oi: int|
            #![trigger pw.result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
            0 <= lt < 128 && 0 <= oi < ctx.geo().o_reg_count() as int ==>
                g2.th[leader + lt].o_tile[oi] == g.th[leader + lt].o_tile[oi]
    } by {
        let _ = wgp[pi];
        assert forall|lt: int, oi: int|
            #![trigger wgp[pi].result_words[lt][ctx.plan.regs.o_regs@[oi].id]]
            0 <= lt < 128 && 0 <= oi < ctx.geo().o_reg_count() as int implies
                g2.th[leader + lt].o_tile[oi] == g.th[leader + lt].o_tile[oi] by {
            let _ = g2.th[leader + lt];
        }
    }
}

proof fn lemma_frame_wg_lane(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, wl: (int, int))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= wl.0 < ctx.geo().n_wgs as int && 0 <= wl.1 < 128,
        tc_inv_shapes(ctx, pre, g) && tc_inv_shapes(ctx, post, g2),
        tc_hopper_wg_ok(ctx, pre, g, wl.0),
        wgmma_frame_hyps(ctx, pre, post, g, g2),
    ensures
        ({
            let leader = 128 * wl.0;
            let t = leader + wl.1;
            let pc = post.threads[t].pc;
            let pcs = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            &&& tc_wg_epoch_of(ctx, g2.th[t].iter, pc) == tc_wg_epoch_of(ctx, g2.th[leader].iter, post.threads[leader].pc)
            &&& (pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat ==> tc_s1_desc_regs_ok(ctx, post, g2, t))
            &&& (pc == pcs.arrive_ce_pc as nat ==> {
                let cs = tc_c_slot(ctx.geo().stages as nat, g2.th[t].iter);
                g2.slots[cs as int] == g.slots[cs as int] && match g2.slots[cs as int] {
                    TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[t].iter && !arrived[t],
                    _ => false,
                }
            })
            &&& (pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat ==> {
                &&& tc_hopper_s2_entry_ok(ctx, post, g2, t)
                &&& (forall|kb: int| 1 <= kb < 4 && pc as int == #[trigger] s2_issue_pc(ctx, kb) ==>
                    spec_current_rd(post.threads[t], lp.da_s->Some_0) == Ok(
                        encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B),
                    ))
            })
        }),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(wgmma_frame_hyps);
    let leader = 128 * wl.0;
    let t = leader + wl.1;
    let pcs = ctx.plan.pcs;
    let _ = (pre.threads[leader + 0], post.threads[leader + 0], pre.threads[leader + wl.1], post.threads[leader + wl.1]);
    let pc = post.threads[t].pc;
    assert(tc_wg_epoch_of(ctx, g2.th[t].iter, pc) == tc_wg_epoch_of(ctx, g2.th[leader].iter, post.threads[leader].pc));
    if pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat {
        if pc == pcs.stage1_pc as nat {
            assert(tc_s1_desc_regs_ok(ctx, post, g2, t));
        } else {
            assert(hopper_pc(ctx, pc) && pc != pcs.stage1_pc as nat && pc != pcs.stage2_pc as nat);
            assert(post.threads[t] == pre.threads[t] && g2.th[t].iter == g.th[t].iter);
            assert(tc_s1_desc_regs_ok(ctx, pre, g, t));
            assert(tc_s1_desc_regs_ok(ctx, post, g2, t));
        }
    }
    if pc == pcs.arrive_ce_pc as nat {
        assert(hopper_pc(ctx, pc) && pc != pcs.stage1_pc as nat && pc != pcs.stage2_pc as nat);
        assert(post.threads[t] == pre.threads[t] && g2.th[t].iter == g.th[t].iter);
        let cs = tc_c_slot(ctx.geo().stages as nat, g2.th[t].iter);
        assert(cs < ctx.geo().stages as nat);
        let _ = (g.slots[cs as int], g2.slots[cs as int]);
        assert(g2.slots[cs as int] == g.slots[cs as int]);
    }
    if pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat {
        if pc == pre.threads[t].pc && g2.th[t].iter == g.th[t].iter {
            lemma_frame_s2_entry_one(ctx, pre, post, g, g2, t);
            assert(post.threads[t] == pre.threads[t]);
        } else {
            assert(pc == pcs.stage2_pc as nat && tc_hopper_s2_entry_ok(ctx, post, g2, t));
        }
    }
}

proof fn lemma_frame_wg_ok(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, wg: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, 0 <= wg < ctx.geo().n_wgs as int,
        tc_inv_shapes(ctx, pre, g) && tc_inv_shapes(ctx, post, g2),
        tc_hopper_wg_ok(ctx, pre, g, wg),
        wgmma_frame_hyps(ctx, pre, post, g, g2),
    ensures
        tc_hopper_wg_ok(ctx, post, g2, wg),
{
    lemma_hopper_pcs_order(ctx);
    lemma_cta_regions_valid(ctx);
    reveal(tc_inv_shapes);
    reveal(wgmma_frame_hyps);
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    let leader = 128 * wg;
    let n_s = (4 * geo.d_halves) as nat;
    let wgc = tc_wgmma_ops_per_iter(geo);
    let _ = (pre.threads[leader], post.threads[leader]);
    let ep_l = tc_wg_epoch_of(ctx, g2.th[leader].iter, post.threads[leader].pc);
    assert(ep_l == tc_wg_epoch_of(ctx, g.th[leader].iter, pre.threads[leader].pc));
    let sub = ep_l % wgc;
    let in_loop_pre = pcs.loop_hdr_pc as nat <= pre.threads[leader].pc < pcs.loop_exit_pc as nat;
    let in_loop_post = pcs.loop_hdr_pc as nat <= post.threads[leader].pc < pcs.loop_exit_pc as nat;
    if in_loop_post && sub != 0 && sub != n_s + 3 {
        assert(in_loop_pre) by {
            if !in_loop_pre {
                vstd::arithmetic::div_mod::lemma_mod_multiples_basic(ctx.num_iters() as int, wgc as int);
                if ep_l == 0 { assert((0int) % (wgc as int) == 0); }
                assert((ep_l as int) % (wgc as int) == 0);
            }
        }
        assert forall|lt: int| #![trigger g2.th[leader + lt]] 0 <= lt < 128 implies {
            let t = leader + lt;
            post.threads[t] == pre.threads[t] && g2.th[t].iter == g.th[t].iter
                && g2.th[t].s1_dots == g.th[t].s1_dots && g2.th[t].o_tile == g.th[t].o_tile
        } by {
            let t = leader + lt;
            let _ = (pre.threads[leader + lt], post.threads[leader + lt]);
            let sub_t = tc_wg_sub_epoch(ctx, pre.threads[t].pc);
            assert(pcs.loop_hdr_pc as nat <= pre.threads[t].pc < pcs.loop_exit_pc as nat) by {
                if pre.threads[t].pc < pcs.loop_hdr_pc as nat || pre.threads[t].pc >= pcs.loop_exit_pc as nat {
                    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(ctx.num_iters() as int, wgc as int);
                    if ep_l == 0 { assert((0int) % (wgc as int) == 0); }
                    assert((ep_l as int) % (wgc as int) == 0);
                }
            }
            assert((g.th[t].iter as int) * (wgc as int) == (wgc as int) * (g.th[t].iter as int)) by (nonlinear_arith);
            vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(g.th[t].iter as int, sub_t as int, wgc as int);
            if sub_t == wgc { vstd::arithmetic::div_mod::lemma_mod_self_0(wgc as int); assert(false); }
            vstd::arithmetic::div_mod::lemma_small_mod(sub_t, wgc);
            assert(sub_t == sub && hopper_pc(ctx, pre.threads[t].pc));
        }
        if 2 <= sub <= n_s + 2 {
            lemma_frame_wg_s1_pending(ctx, pre, post, g, g2, (wg, if sub <= n_s + 1 { (sub - 1) as nat } else { n_s }, sub == n_s + 2));
        } else if n_s + 5 <= sub {
            lemma_frame_wg_s2_pending(ctx, pre, post, g, g2, (wg, if sub <= n_s + 8 { (sub - n_s - 4) as nat } else { 4nat }, sub > n_s + 8));
        }
    } else if !in_loop_post || sub == 0 || sub == n_s + 3 {
        assert(!in_loop_pre || sub == 0 || sub == n_s + 3) by {
            if !in_loop_post {
                vstd::arithmetic::div_mod::lemma_mod_multiples_basic(ctx.num_iters() as int, wgc as int);
                if ep_l == 0 { assert((0int) % (wgc as int) == 0); }
                assert((ep_l as int) % (wgc as int) == 0);
            }
        }
    }
    assert forall|lt: int| #![trigger post.threads[leader + lt]] 0 <= lt < 128 implies {
        let t = leader + lt;
        let pc = post.threads[t].pc;
        &&& tc_wg_epoch_of(ctx, g2.th[t].iter, pc) == ep_l
        &&& (pcs.stage1_pc as nat <= pc <= s1_commit_pc(ctx) as nat ==> tc_s1_desc_regs_ok(ctx, post, g2, t))
        &&& (pc == pcs.arrive_ce_pc as nat ==> match g2.slots[tc_c_slot(geo.stages as nat, g2.th[t].iter) as int] {
            TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == g2.th[t].iter && !arrived[t],
            _ => false,
        })
        &&& (pcs.stage2_pc as nat <= pc < pcs.advance_pc as nat ==> {
            &&& tc_hopper_s2_entry_ok(ctx, post, g2, t)
            &&& (forall|kb: int| 1 <= kb < 4 && pc as int == #[trigger] s2_issue_pc(ctx, kb) ==>
                spec_current_rd(post.threads[t], ctx.plan.lp.da_s->Some_0) == Ok(
                    encode_general_wgmma_desc(ctx.vt_base() + 32 * kb, 16, 1024, SwizzleKind::Xor128B),
                ))
        })
    } by {
        lemma_frame_wg_lane(ctx, pre, post, g, g2, (wg, lt));
    }
}

/// Non-Hopper frame preservation: any step that neither moves a thread inside Hopper PCs
/// nor modifies `V_T` / active `pending_wgmmas` preserves `tc_wgmma_local_inv`.
pub proof fn lemma_wgmma_local_frame(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g), tc_cta_inv(ctx, post, g2),
        tc_wgmma_local_inv(ctx, pre, g),
        wgmma_frame_hyps(ctx, pre, post, g, g2),
    ensures
        tc_wgmma_local_inv(ctx, post, g2),
{
    reveal(tc_wgmma_local_inv);
    lemma_frame_global_ok(ctx, pre, post, g, g2);
    lemma_frame_vt_ok(ctx, pre, post, g, g2);
    assert forall|wg: int| 0 <= wg < ctx.geo().n_wgs as int implies #[trigger] tc_hopper_wg_ok(ctx, post, g2, wg) by {
        lemma_frame_wg_ok(ctx, pre, post, g, g2, wg);
    }
}

} // verus!
