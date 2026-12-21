//! Finalize the transposed tile at the trailing CTA barrier.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_smem_tiles::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_fence::*;
use super::cta_wgmma_vt_model::*;
use super::cta_wgmma_vt_sync::*;
use super::plan_types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// `BarSync` at `vt_bar_post_pc`: publishes `V_T` (`g2.vt.ready = true`) to all CTA threads.
proof fn lemma_vt_bar_post_smem(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc
                == ctx.plan.lp.vt_bar_post_pc as nat,
        g2 == (TcCtaGhost { vt: TcVtGhost { ready: true, ..g.vt }, ..g }),
        cta_state_shapes(post, ctx.n_threads()),
        post == (CtaState {
            threads: post.threads,
            vclock: post.vclock,
            tma_acquired: post.tma_acquired,
            bar_epoch: post.bar_epoch,
            ..pre
        }),
        forall|t: int, u: int, v: int|
            #![trigger post.vclock[t][v], pre.vclock[u][v]]
            0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() && 0 <= v < ctx.n_threads()
                ==> post.vclock[t][v] >= pre.vclock[u][v],
        forall|t: int, mb: int|
            0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb)
                ==> post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb]
                >= pre.tma_acquired[t][mb],
        forall|gw: int|
            0 <= gw < ctx.n_threads() / 32 ==> g.vt.warps_done[gw] == (4 * tc_vt_spw(
                ctx.geo(),
            )) as nat,
        forall|t: int| 0 <= t < ctx.n_threads() ==> g.vt.fenced[t],
    ensures
        tc_inv_smem(ctx, post, g2),
        forall|a: int|
            ctx.vt_base() <= a < ctx.vt_base() + (ctx.geo().feat_dim as int) * 128
                ==> !#[trigger] post.smem_unpublished_generic.dom().contains(a),
{
    hide(tc_hopper_wg_ok);
    hide(tc_swz_half_addr);
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.lp.vt_bar_post_pc as nat;
    assert forall|a: int|
        ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128 implies !(
    #[trigger] post.smem_unpublished_generic.dom().contains(a)) && (forall|t: int|
        0 <= t < n ==> #[trigger] smem_byte_readable(
            post.vclock[t],
            post.tma_acquired[t],
            post,
            a,
            true,
        )) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[0]);
        lemma_smem_parts(ctx, pre, g);
        let (d, j) = lemma_vt_byte_to_cell(ctx, a);
        let gw = (d / 16) / tc_vt_spw(geo);
        touch(g.vt.warps_done[gw]);
        touch(g.th[32 * gw]);
        assert(g.vt.fenced[32 * gw + 0]);
        touch(tc_swz_half_addr(ctx.vt_base(), d, j));
        assert(hopper_vt_cell(ctx, pre, g, d, j));
        let p = tc_swz_half_addr(ctx.vt_base(), d, j);
        assert(smem_halves(pre.smem).dom().contains(p));
        assert(post.smem.dom().contains(a));
        assert(!post.smem_unpublished_generic.dom().contains(a)
            && !post.smem_tma_sync.dom().contains(a));
        assert forall|t: int| 0 <= t < n implies #[trigger] smem_byte_readable(
            post.vclock[t],
            post.tma_acquired[t],
            post,
            a,
            true,
        ) by {
            if post.smem_last_write.dom().contains(a) {
                let (w, clk) = pre.smem_last_write[a];
                assert((w as int) < n && clk <= pre.vclock[w as int][w as int]
                    && post.vclock[t][w as int] >= pre.vclock[w as int][w as int]);
            }
        }
    }
    assert(tc_inv_smem(ctx, post, g2)) by {
        let mid = CtaState { threads: pre.threads, ..post };
        assert(cta_state_shapes(mid, n)) by {
            reveal(tc_inv_shapes);
        }
        lemma_hopper_vclock_mono_smem(ctx, pre, mid, g);
        lemma_smem_parts(ctx, mid, g);
        lemma_smem_parts(ctx, post, g2);
        lemma_vt_active(ctx, pre, g, 0);
        lemma_vt_input_tiles(ctx, mid, post, g);
        reveal(spec_smem_write_observed);
        assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
            let o = post.smem_unpublished_generic[a] as int;
            0 <= o < n && post.smem_last_write.dom().contains(a) && spec_smem_write_observed(
                post,
                o,
                a,
            )
        } by {
            touch(mid.smem_unpublished_generic.dom().contains(a));
        }
        assert forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies {
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            forall|t: int|
                0 <= t < n && #[trigger] post.threads[t].pc > pc && g2.th[t].iter == g2.vt.iter
                    ==> smem_byte_readable(post.vclock[t], post.tma_acquired[t], post, phys, true)
                    && smem_byte_readable(
                    post.vclock[t],
                    post.tma_acquired[t],
                    post,
                    phys + 1,
                    true,
                )
        } by {
            lemma_vt_cell_in_span(ctx, d, j);
            let p = tc_swz_half_addr(ctx.vt_base(), d, j);
            touch(post.smem_unpublished_generic.dom().contains(p));
            touch(post.smem_unpublished_generic.dom().contains(p + 1));
            touch(g.vt.warps_done[(d / 16) / tc_vt_spw(geo)]);
        }
        assert forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(
            ctx,
            post,
            g2,
            d,
            j,
        ) by {
            let p = tc_swz_half_addr(ctx.vt_base(), d, j);
            touch(p);
            assert(hopper_vt_cell(ctx, mid, g, d, j));
            let gw = (d / 16) / tc_vt_spw(geo);
            assert(0 <= gw < n / 32 && g.vt.warps_done[gw] == 4 * tc_vt_spw(geo));
        }
    }
}

pub proof fn lemma_hopper_step_vt_bar_post(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g),
        tc_wgmma_local_inv(ctx, pre, g),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc
                == ctx.plan.lp.vt_bar_post_pc as nat,
    ensures
        res.1.q_phase == g.q_phase && res.1.row_scores == g.row_scores && res.1.epi == g.epi
            && res.1.slots == g.slots,
        res.1.vt.iter == g.vt.iter,
        res.1.th == g.th,
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            res.0,
        ),
        ({
            let n = ctx.n_threads();
            let pc = ctx.plan.lp.vt_bar_post_pc as nat;
            let mvc = vclock_join_range(pre.vclock, 0, n as int, n);
            let macq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
            res.0 == (CtaState {
                threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
                vclock: Seq::new(n, |t: int| vclock_tick(mvc, t)),
                tma_acquired: Seq::new(n, |_: int| macq),
                bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
                ..pre
            })
        }),
        tc_cta_inv(ctx, res.0, res.1),
        tc_wgmma_local_inv(ctx, res.0, res.1),
{
    hide(tc_vt_warp_epoch_of);
    hide(tc_vt_strip_lane_ok);
    hide(tc_swz_half_addr);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_extract_vt_valid(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.lp.vt_bar_post_pc as nat;
    lemma_vt_fence_epoch(ctx);
    lemma_vt_active(ctx, pre, g, 0);
    assert(cta_state_shapes(pre, n) && (forall|t: int|
        0 <= t < n ==> {
            (#[trigger] g.th[t]).iter == g.vt.iter && g.vt.fenced[t] && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0]
        }) && (forall|gw: int|
        0 <= gw < (n / 32) as int ==> g.vt.warps_done[gw] == (4 * tc_vt_spw(geo)) as nat)) by {
        reveal(tc_inv_shapes);
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[0]);
        assert forall|t: int| 0 <= t < n implies (#[trigger] g.th[t]).iter == g.vt.iter
            && g.vt.fenced[t] && pre.bar_epoch[t] == pre.bar_epoch[0] && pre.block_branch_history[t]
            == pre.block_branch_history[0] by {
            touch(pre.threads[t]);
            touch(pre.bar_epoch[t]);
            assert(pre.bar_epoch[t] == pre.bar_epoch[0]);
            assert(pre.bar_epoch[t] == tc_bar_epoch_of(ctx, g.th[t].iter, pc));
            assert(pre.bar_epoch[0] == tc_bar_epoch_of(ctx, g.th[0].iter, pc));
            if geo.n_wgs == 2 {
                assert(tc_loop_bars_per_iter(geo) == 2);
                assert(g.th[t].iter * tc_loop_bars_per_iter(geo) == 2 * g.th[t].iter)
                    by (nonlinear_arith)
                    requires
                        tc_loop_bars_per_iter(geo) == 2,
                ;
                assert(g.th[0].iter * tc_loop_bars_per_iter(geo) == 2 * g.th[0].iter)
                    by (nonlinear_arith)
                    requires
                        tc_loop_bars_per_iter(geo) == 2,
                ;
            }
        }
        assert forall|gw: int| 0 <= gw < (n / 32) as int implies g.vt.warps_done[gw] == (4
            * tc_vt_spw(geo)) as nat by {
            touch(g.vt.warps_done[gw]);
            touch(pre.threads[32 * gw]);
        }
    }
    assert forall|t: int|
        #![trigger pre.threads[t]]
        #![trigger pre.bar_epoch[t]]
        #![trigger pre.block_branch_history[t]]
        0 <= t < n implies pre.threads[t].pc == pc && pre.bar_epoch[t] == pre.bar_epoch[0]
        && pre.block_branch_history[t] == pre.block_branch_history[0] by {
        touch(g.th[t]);
    }
    assert(g.vt.warps_done.len() == n / 32 && g.vt.fenced.len() == n) by {
        reveal(tc_inv_shapes);
    }
    let post = lemma_model_bar_sync(hopper_step_env(ctx), ctx.svc, ctx.c, pre, pc);
    let g2 = TcCtaGhost { vt: TcVtGhost { ready: true, ..g.vt }, ..g };
    lemma_vt_bar_common_inv(ctx, pre, post, g, g2, pc);
    assert forall|t: int| 0 <= t < n implies #[trigger] g.vt.fenced[t] by {
        touch(g.th[t]);
    }
    lemma_vt_bar_post_smem(ctx, pre, post, g, g2);
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g2,
            #[trigger] post.pending_loads[i],
        ) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g2,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            assert(tc_pending_wgmma_ok(ctx, g, pre.pending_wgmmas[pi]));
        }
    }
    assert(tc_wgmma_local_inv(ctx, post, g2)) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[0]);
        assert(post.threads[0].pc == ctx.plan.lp.wgmma_wait_s1_pc as nat);
        lemma_vt_wg_frame(ctx, pre, post, g, g2);
    }
    (post, g2)
}

} // verus!
