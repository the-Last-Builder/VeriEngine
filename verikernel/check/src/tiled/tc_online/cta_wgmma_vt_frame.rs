//! CTA shape and thread preservation common to matrix loads and stores.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_pat_sound::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_ctrl::*;
use super::cta_wgmma_spec::*;
use super::cta_wgmma_vt_addr::*;
use super::plan_types::*;
use super::v_transpose_addr::*;
use super::v_transpose_hopper::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// A matrix instruction ends a swizzle sequence. At the next PC only the
/// persistent row, column and base registers can have live values.
pub proof fn lemma_vt_matrix_lane(ctx: TcCtaCtx, th: ThreadState, out: ThreadState, cs: nat, t: int, pos: (int, int))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= pos.0 < tc_vt_spw(ctx.geo()) && 0 <= pos.1 < 4,
        th.pc == vt_ld_pc(ctx, pos.0, pos.1) || th.pc == vt_st_pc(ctx, pos.0, pos.1),
        out.pc == th.pc + 1,
        spec_state_reg_counts_match(th, &ctx.p), out.r.len() == th.r.len(),
        forall|id: u32| (id as int) < th.r.len() && id != ctx.plan.lp.lsc@[0].id && id != ctx.plan.lp.lsc@[1].id
            && id != ctx.plan.lp.lsc@[2].id && id != ctx.plan.lp.lsc@[3].id ==> #[trigger] out.r[id as int] == th.r[id as int],
        tc_vt_strip_lane_ok(ctx, th, cs, t / 32, t % 32, pos.0),
        spec_current_r(th, ctx.plan.lp.lsc@[13]) == Ok(ctx.vt_base()),
    ensures
        tc_vt_strip_lane_ok(ctx, out, cs, t / 32, t % 32, 0),
        tc_vt_spw(ctx.geo()) == 2 ==> tc_vt_strip_lane_ok(ctx, out, cs, t / 32, t % 32, 1),
        spec_current_r(out, ctx.plan.lp.lsc@[13]) == Ok(ctx.vt_base()),
        tc_vt_spw(ctx.geo()) == 2 ==> out.pc != (ctx.plan.lp.vt_start_pc as int) + 72,
{
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    let lsc = ctx.plan.lp.lsc@;
    assert forall|i: int| 4 <= i < 16 implies #[trigger] spec_current_r(out, lsc[i]) == spec_current_r(th, lsc[i]) by {
        reveal(tc_regs_disjoint);
        touch(out.r[lsc[i].id as int]);
    }
    let pc = out.pc as int;
    let sl = pos.0;
    assert forall|j: int| #![trigger vt_jtile_pc(ctx, sl, j)] 0 <= j < 4 implies {
        let pj = vt_jtile_pc(ctx, sl, j);
        let swz0 = if j == 0 { pj } else { pj + 1 };
        let swz1 = if j == 0 { swz0 + 7 } else { swz0 + 8 };
        &&& !(swz0 <= pc <= vt_ld_pc(ctx, sl, j))
        &&& (swz1 <= pc <= vt_st_pc(ctx, sl, j) ==> j == 0 && pc == swz1)
    } by {}
    assert(tc_vt_strip_lane_ok(ctx, out, cs, t / 32, t % 32, sl));
}

proof fn lemma_vt_matrix_threads(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, gw: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < ctx.n_threads() / 32,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        g2.th == g.th && g2.slots == g.slots && g2.epi == g.epi && g2.row_scores == g.row_scores
            && g2.q_phase == g.q_phase && g2.vt.ready == g.vt.ready,
        g2.vt.fenced.len() == ctx.n_threads() && g2.vt.warps_done.len() == ctx.n_threads() / 32,
        post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            && post.events == pre.events && post.bar_epoch == pre.bar_epoch && post.wg_reg_cap == pre.wg_reg_cap
            && post.block_branch_history == pre.block_branch_history && post.wg_branch_history == pre.wg_branch_history
            && post.warp_branch_history == pre.warp_branch_history,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            && post.pending_wgmmas == pre.pending_wgmmas && post.next_bulk_group == pre.next_bulk_group,
        ctx.plan.lp.vt_start_pc <= pre.threads[32 * gw].pc <= ctx.plan.lp.vt_bar_post_pc,
        forall|t: int| 0 <= t < ctx.n_threads() ==> {
            let th = #[trigger] post.threads[t];
            let old_th = pre.threads[t];
            &&& (th == old_th || (ctx.plan.lp.vt_start_pc < old_th.pc < ctx.plan.lp.vt_fence_pc && th.pc == old_th.pc + 1))
            &&& th.mem == old_th.mem && th.p == old_th.p && th.f == old_th.f && th.h == old_th.h
            &&& th.r.len() == old_th.r.len() && th.rd == old_th.rd
            &&& (spec_state_well_formed(old_th) ==> spec_state_well_formed(th))
            &&& (forall|id: u32| (id as int) < old_th.r.len() && id != ctx.plan.lp.lsc@[0].id && id != ctx.plan.lp.lsc@[1].id
                && id != ctx.plan.lp.lsc@[2].id && id != ctx.plan.lp.lsc@[3].id ==> th.r[id as int] == old_th.r[id as int])
        },
    ensures tc_inv_threads(ctx, post, g2),
{
    hide(tc_hopper_vt_ok);
    hide(tc_th_prologue_ok);
    hide(tc_th_epi_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_active(ctx, pre, g, 32 * gw);
    let n = ctx.n_threads();
    let lsc = ctx.plan.lp.lsc@;
    assert(tc_inv_threads(ctx, post, g2)) by {
        reveal(tc_inv_threads);
        assert forall|t: int| 0 <= t < n implies
            tc_th_persist_ok(ctx, post, g2, t) && tc_th_loop_ok(ctx, post, g2, t) by {
            reveal(tc_regs_disjoint);
            assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t));
            touch(post.threads[t]);
            touch(lsc[0]); touch(lsc[1]); touch(lsc[2]); touch(lsc[3]);
        }
    }
}

pub proof fn lemma_vt_matrix_frame(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, gw: int)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= gw < ctx.n_threads() / 32,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        g2.th == g.th && g2.slots == g.slots && g2.epi == g.epi && g2.row_scores == g.row_scores
            && g2.q_phase == g.q_phase && g2.vt.ready == g.vt.ready,
        g2.vt.fenced.len() == ctx.n_threads() && g2.vt.warps_done.len() == ctx.n_threads() / 32,
        post.ideal_regs == pre.ideal_regs && post.global_ideal == pre.global_ideal
            && post.events == pre.events && post.bar_epoch == pre.bar_epoch && post.wg_reg_cap == pre.wg_reg_cap
            && post.block_branch_history == pre.block_branch_history && post.wg_branch_history == pre.wg_branch_history
            && post.warp_branch_history == pre.warp_branch_history,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            && post.pending_wgmmas == pre.pending_wgmmas && post.next_bulk_group == pre.next_bulk_group,
        ctx.plan.lp.vt_start_pc <= pre.threads[32 * gw].pc <= ctx.plan.lp.vt_bar_post_pc,
        forall|t: int| 0 <= t < ctx.n_threads() ==> {
            let th = #[trigger] post.threads[t];
            let old_th = pre.threads[t];
            &&& (th == old_th || (ctx.plan.lp.vt_start_pc < old_th.pc < ctx.plan.lp.vt_fence_pc && th.pc == old_th.pc + 1))
            &&& th.mem == old_th.mem && th.p == old_th.p && th.f == old_th.f && th.h == old_th.h
            &&& th.r.len() == old_th.r.len() && th.rd == old_th.rd
            &&& (spec_state_well_formed(old_th) ==> spec_state_well_formed(th))
            &&& (forall|id: u32| (id as int) < old_th.r.len() && id != ctx.plan.lp.lsc@[0].id && id != ctx.plan.lp.lsc@[1].id
                && id != ctx.plan.lp.lsc@[2].id && id != ctx.plan.lp.lsc@[3].id ==> th.r[id as int] == old_th.r[id as int])
        },
    ensures
        tc_inv_shapes(ctx, post, g2), tc_inv_pending(ctx, post, g2), tc_inv_events(ctx, post, g2),
        tc_inv_threads(ctx, post, g2),
        forall|t: int| 0 <= t < ctx.n_threads() ==> ctx.plan.lp.vt_start_pc <= (#[trigger] post.threads[t]).pc <= ctx.plan.lp.vt_bar_post_pc,
{
    hide(tc_hopper_vt_ok);
    hide(spec_state_well_formed);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_vt_active(ctx, pre, g, 32 * gw);
    let n = ctx.n_threads();
    let lsc = ctx.plan.lp.lsc@;
    assert forall|t: int| 0 <= t < n implies ctx.plan.lp.vt_start_pc <= (#[trigger] post.threads[t]).pc <= ctx.plan.lp.vt_bar_post_pc by {
        touch(pre.threads[t]);
    }
    assert(tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] post.threads[t];
            let gt = g.th[t];
            &&& th.pc < ctx.lines().len() && spec_state_well_formed(th) && spec_state_reg_counts_match(th, &ctx.p)
            &&& gt.iter <= ctx.num_iters()
            &&& gt.slot_laps.len() == ctx.geo().stages as nat && gt.empty_laps.len() == ctx.geo().stages as nat
            &&& gt.s1_dots.len() == ctx.geo().s_reg_count() && gt.s_scaled.len() == ctx.geo().s_reg_count()
            &&& gt.p_f32.len() == ctx.geo().s_reg_count() && gt.p_bf16.len() == ctx.geo().s_reg_count()
            &&& gt.o_acc.len() == ctx.geo().o_reg_count() && gt.o_tile.len() == ctx.geo().o_reg_count()
            &&& gt.o_norm_f32.len() == ctx.geo().o_reg_count() && gt.o_out_bf16.len() == ctx.geo().o_reg_count()
            &&& post.bar_epoch[t] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
            &&& post.block_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Block)
            &&& post.warp_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warp)
            &&& post.wg_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warpgroup)
            &&& (t > 0 ==> th.mem == ctx.mem)
            &&& (t == 0 && (forall|ti: int| 0 <= ti < (ctx.geo().n_wgs * ctx.geo().d_halves) as int ==> !#[trigger] g.epi.store_retired[ti]) ==> th.mem == ctx.mem)
        } by {
            touch(pre.threads[t]);
        }
    }
    assert(tc_inv_events(ctx, post, g2)) by { reveal(tc_inv_events); }
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        assert(pre.pending_stores.len() == 0) by {
            if pre.pending_stores.len() > 0 { touch(pre.pending_stores[0]); }
        }
    }
    lemma_vt_matrix_threads(ctx, pre, post, g, g2, gw);
}

pub proof fn lemma_vt_matrix_local(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, pos: (int, int, int, bool),
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= pos.0 < ctx.n_threads() / 32, 0 <= pos.1 < tc_vt_spw(ctx.geo()), 0 <= pos.2 < 4,
        tc_hopper_vt_ok(ctx, pre, g), !g.vt.ready, g.vt.warps_done.len() == ctx.n_threads() / 32,
        g2.th == g.th && g2.vt.fenced == g.vt.fenced && !g2.vt.ready && g2.vt.iter == g.vt.iter,
        g2.vt.warps_done == (if pos.3 { g.vt.warps_done.update(pos.0, g.vt.warps_done[pos.0] + 1) } else { g.vt.warps_done }),
        g.vt.warps_done[pos.0] == pos.1 * 4 + pos.2,
        !pos.3 ==> tc_vt_loaded_tile_ok(ctx, post, g2, pos.0, pos.1, pos.2),
        ctx.plan.lp.vt_start_pc <= pre.threads[0].pc <= ctx.plan.lp.vt_bar_post_pc,
        forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64 ==> vt_unpub_cell_ok(ctx, post, g2, d, j),
        forall|t: int| 0 <= t < ctx.n_threads() && !(32 * pos.0 <= t < 32 * pos.0 + 32) ==>
            (#[trigger] post.threads[t]) == pre.threads[t] && post.packed_regs[t] == pre.packed_regs[t],
        forall|l: int| 0 <= l < 32 ==> {
            let th = pre.threads[32 * pos.0 + l];
            let out = #[trigger] post.threads[32 * pos.0 + l];
            &&& th.pc == (if pos.3 { vt_st_pc(ctx, pos.1, pos.2) } else { vt_ld_pc(ctx, pos.1, pos.2) })
            &&& spec_state_reg_counts_match(th, &ctx.p)
            &&& out.pc == th.pc + 1 && out.r.len() == th.r.len()
            &&& (forall|id: u32| (id as int) < th.r.len() && id != ctx.plan.lp.lsc@[0].id && id != ctx.plan.lp.lsc@[1].id
                && id != ctx.plan.lp.lsc@[2].id && id != ctx.plan.lp.lsc@[3].id ==> #[trigger] out.r[id as int] == th.r[id as int])
        },
    ensures tc_hopper_vt_ok(ctx, post, g2),
{
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    let (gw, s_loc, j, store) = pos;
    let s_loc_j = (s_loc, j);
    let pc = if store { vt_st_pc(ctx, s_loc, j) as nat } else { vt_ld_pc(ctx, s_loc, j) as nat };
    let next_epoch = (2 * (s_loc * 4 + j) + if store { 2int } else { 1int }) as nat;
    let n = ctx.n_threads();
    let leader = 32 * gw;
    let cs = tc_c_slot(ctx.geo().stages as nat, g.vt.iter);
    let lsc = ctx.plan.lp.lsc@;
    lemma_vt_matrix_lines(ctx, s_loc, j);
    touch(post.threads[leader + 0]);
    touch(post.threads[0]);
    assert forall|t: int| 0 <= t < n implies {
        let th = #[trigger] post.threads[t];
        &&& g2.th[t].iter == g2.vt.iter
        &&& tc_vt_strip_lane_ok(ctx, th, cs, t / 32, t % 32, 0)
        &&& (tc_vt_spw(ctx.geo()) == 2 ==> tc_vt_strip_lane_ok(ctx, th, cs, t / 32, t % 32, 1))
        &&& (th.pc > ctx.plan.lp.vt_start_pc ==> spec_current_r(th, lsc[13]) == Ok(ctx.vt_base()))
        &&& (g.vt.fenced[t] <==> th.pc > ctx.plan.lp.vt_fence_pc)
        &&& ctx.plan.lp.vt_start_pc <= th.pc <= ctx.plan.lp.vt_bar_post_pc
        &&& (tc_vt_spw(ctx.geo()) == 2 && th.pc == (ctx.plan.lp.vt_start_pc as int) + 72 ==> spec_current_r(th, lsc[11]) == Ok(2 * (t / 32)))
    } by {
        touch(pre.threads[t]);
        if leader <= t < leader + 32 {
            touch(pre.threads[leader + (t - leader)]);
            touch(post.threads[leader + (t - leader)]);
            lemma_vt_matrix_lane(ctx, pre.threads[t], post.threads[t], cs, t, s_loc_j);
        }
    }
    assert forall|gw2: int| 0 <= gw2 < (n / 32) as int implies {
        let wep = tc_vt_warp_epoch_of(ctx, post.threads[32 * gw2].pc);
        let done = #[trigger] g2.vt.warps_done[gw2];
        &&& done <= (4 * tc_vt_spw(ctx.geo())) as nat
        &&& (wep == 2 * done || (done < (4 * tc_vt_spw(ctx.geo())) as nat && wep == 2 * done + 1))
        &&& (forall|l: int| 0 <= l < 32 ==> tc_vt_warp_epoch_of(ctx, (#[trigger] post.threads[32 * gw2 + l]).pc) == wep)
        &&& (forall|sl: int, j2: int| 0 <= sl < tc_vt_spw(ctx.geo()) && 0 <= j2 < 4 && wep == (2 * (sl * 4 + j2) + 1) as nat ==>
            #[trigger] tc_vt_loaded_tile_ok(ctx, post, g2, gw2, sl, j2))
    } by {
        touch(g.vt.warps_done[gw2]);
        if gw2 == gw {
            assert(g2.vt.warps_done[gw] == s_loc * 4 + j + if store { 1int } else { 0int });
            assert(post.threads[leader].pc == pc + 1);
            assert(tc_vt_warp_epoch_of(ctx, pc + 1) == next_epoch);
            assert forall|l: int| 0 <= l < 32 implies tc_vt_warp_epoch_of(ctx, (#[trigger] post.threads[leader + l]).pc) == next_epoch by {
                touch(post.threads[leader + l]);
            }
        } else {
            assert(g2.vt.warps_done[gw2] == g.vt.warps_done[gw2]);
            assert(post.threads[32 * gw2] == pre.threads[32 * gw2]);
            assert forall|l: int| 0 <= l < 32 implies (#[trigger] post.threads[32 * gw2 + l]) == pre.threads[32 * gw2 + l] by {}
            assert forall|sl: int, j2: int| 0 <= sl < tc_vt_spw(ctx.geo()) && 0 <= j2 < 4
                && tc_vt_warp_epoch_of(ctx, post.threads[32 * gw2].pc) == (2 * (sl * 4 + j2) + 1) as nat
                implies #[trigger] tc_vt_loaded_tile_ok(ctx, post, g2, gw2, sl, j2) by {
                assert(tc_vt_loaded_tile_ok(ctx, pre, g, gw2, sl, j2));
                assert forall|dj: int, dd: int| 0 <= dj < 16 && 0 <= dd < 16 implies {
                    let (ln, i, h) = #[trigger] hopper_cell_slot(true, dj, dd);
                    post.threads[32 * gw2 + ln] == pre.threads[32 * gw2 + ln]
                        && post.packed_regs[32 * gw2 + ln] == pre.packed_regs[32 * gw2 + ln]
                } by {
                    let (ln, _, _) = hopper_cell_slot(true, dj, dd);
                    touch(post.threads[32 * gw2 + ln]);
                }
            }
        }
    }
}

/// Only cells in the current tile become visible to all lanes of the storing warp.
pub(super) proof fn lemma_vt_tile_publication(
    ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost, pos: (int, int, int),
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        0 <= pos.0 < (ctx.n_threads() / 32) as int && 0 <= pos.1 < tc_vt_spw(ctx.geo()) && 0 <= pos.2 < 4,
        tc_inv_shapes(ctx, pre, g), cta_state_shapes(post, ctx.n_threads()),
        tc_hopper_vt_ok(ctx, pre, g),
        ctx.plan.lp.vt_start_pc as nat <= pre.threads[0].pc <= ctx.plan.lp.vt_bar_post_pc as nat,
        g.vt.warps_done[pos.0] == (pos.1 * 4 + pos.2) as nat,
        g2.vt == (TcVtGhost { warps_done: g.vt.warps_done.update(pos.0, (g.vt.warps_done[pos.0] + 1) as nat), ..g.vt }),
        forall|l: int| 0 <= l < 32 ==> !#[trigger] g.vt.fenced[32 * pos.0 + l],
        forall|t: int, u: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|d: int, j2: int| 0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64 ==> {
            let phys = #[trigger] tc_swz_half_addr(ctx.vt_base(), d, j2);
            if d / 16 == tc_vt_spw(ctx.geo()) * pos.0 + pos.1 && j2 / 16 == pos.2 {
                forall|l: int| #![trigger spec_smem_write_observed(post, 32 * pos.0 + l, phys)]
                    #![trigger spec_smem_write_observed(post, 32 * pos.0 + l, phys + 1)]
                    0 <= l < 32 ==> spec_smem_write_observed(post, 32 * pos.0 + l, phys)
                        && spec_smem_write_observed(post, 32 * pos.0 + l, phys + 1)
            } else {
                &&& post.smem_last_write.get(phys) == pre.smem_last_write.get(phys)
                &&& post.smem_last_write.get(phys + 1) == pre.smem_last_write.get(phys + 1)
                &&& post.smem_unpublished_generic.get(phys) == pre.smem_unpublished_generic.get(phys)
                &&& post.smem_unpublished_generic.get(phys + 1) == pre.smem_unpublished_generic.get(phys + 1)
            }
        },
    ensures
        forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64 ==> vt_unpub_cell_ok(ctx, post, g2, d, j),
{
    hide(tc_swz_half_addr);
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_pcs_order(ctx);
    let (gw, sl, j) = pos;
    let strip = tc_vt_spw(ctx.geo()) * gw + sl;
    let n = ctx.n_threads();
    reveal(tc_inv_shapes);
    assert forall|d: int, j2: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j2)]
        0 <= d < ctx.geo().feat_dim as int && 0 <= j2 < 64 implies vt_unpub_cell_ok(ctx, post, g2, d, j2) by {
        let phys = tc_swz_half_addr(ctx.vt_base(), d, j2);
        let gw2 = (d / 16) / tc_vt_spw(ctx.geo());
        let ord = ((d / 16) % tc_vt_spw(ctx.geo())) * 4 + j2 / 16;
        assert(0 <= gw2 < n / 32);
        if d / 16 == strip && j2 / 16 == j {
            assert(gw2 == gw && ord + 1 == g2.vt.warps_done[gw2]);
            assert forall|l: int| 0 <= l < 32 implies !#[trigger] g2.vt.fenced[32 * gw2 + l] by {}
        } else {
            super::cta_wgmma_inv_frame::lemma_frame_vt_unpub_cell(ctx, pre, post, g, g, (d, j2));
            assert((ord < g.vt.warps_done[gw2]) == (ord < g2.vt.warps_done[gw2]));
        }
    }
}

} // verus!
