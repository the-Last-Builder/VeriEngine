//! Hopper (`TcBackend::Wgmma`) cooperative `V -> V_T` synchronization proofs:
//! `vt_bar_pre_pc` (`n_wgs == 2`), `vt_fence_pc` (`FenceProxyAsyncSharedCta`),
//! and `vt_bar_post_pc` (`BarSync` establishing `g.vt.ready`).
pub use super::cta_wgmma_vt_fence::*;
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_wgmma_frame::*;
use super::cta_wgmma_inv::*;
use super::cta_wgmma_s1_ctrl::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_smem_tiles::*;
use super::cta_wgmma_spec::*;
use super::cta_wgmma_vt_addr::*;
use super::cta_wgmma_vt_model::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use super::types::*;
use crate::tiled::pipeline::cta_wgmma_model::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Shared `tc_inv_{shapes,barriers,events,threads}` preservation for `BarSync` at
/// `after_s1_pc` (`n_wgs == 2`) or `vt_bar_post_pc`.
proof fn lemma_vt_bar_common_inv(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    pc: nat,
)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        (ctx.geo().n_wgs == 2 && pc == ctx.plan.pcs.after_s1_pc as nat)
            || pc == ctx.plan.lp.vt_bar_post_pc as nat,
        tc_inv_shapes(ctx, pre, g), tc_inv_barriers(ctx, pre, g),
        tc_inv_events(ctx, pre, g), tc_inv_threads(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.epi == g.epi
            && g2.row_scores == g.row_scores && g2.th == g.th,
        g2.vt.warps_done.len() == ctx.n_threads() / 32 && g2.vt.fenced.len() == ctx.n_threads(),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == pc
            && post.threads[t] == spec_with_pc(pre.threads[t], pc + 1)
            && post.bar_epoch[t] == pre.bar_epoch[t] + 1,
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
            && post.events == pre.events && post.global_ideal == pre.global_ideal
            && post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            && post.barrier_released == pre.barrier_released
            && post.barrier_release_clock == pre.barrier_release_clock
            && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.barrier_phase_tma == pre.barrier_phase_tma
            && post.consumer_cursor == pre.consumer_cursor && post.pending_loads == pre.pending_loads
            && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history
            && post.wg_branch_history == pre.wg_branch_history && post.wg_reg_cap == pre.wg_reg_cap,
        forall|t: int, u: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() ==> post.vclock[t][u] >= pre.vclock[t][u],
        forall|t: int, mb: int| 0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
    ensures
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
        tc_inv_threads(ctx, post, g2),
{
    hide(tc_scaled_score);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    let n = ctx.n_threads();
    let pcs = ctx.plan.pcs;
    reveal(tc_inv_shapes);
    assert(tc_inv_shapes(ctx, post, g2)) by {
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] post.threads[t];
            let gt = g2.th[t];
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
            &&& (t == 0 && (forall|ti: int| 0 <= ti < (ctx.geo().n_wgs * ctx.geo().d_halves) as int ==> !#[trigger] g2.epi.store_retired[ti]) ==> th.mem == ctx.mem)
        } by {
            touch(pre.threads[t]);
            lemma_hopper_wf_set_reg(&ctx.p, pre.threads[t], ctx.plan.regs.d0, ctx.plan.regs.desc_k, 0, pc + 1);
        }
    }
    assert forall|t: int| 0 <= t < n implies
        ((#[trigger] post.threads[t]).pc > pcs.bar0_pc as nat) == (pre.threads[t].pc > pcs.bar0_pc as nat) by {
        touch(pre.threads[t]);
    }
    touch(pre.threads[0]);
    lemma_hopper_vclock_mono_barriers(ctx, pre, post, g);
    lemma_barriers_ghost_eq(ctx, post, g, g2);
    assert(tc_inv_events(ctx, post, g2)) by { reveal(tc_inv_events); }
    assert(tc_inv_threads(ctx, post, g2)) by {
        reveal(tc_inv_threads);
        assert forall|t: int| 0 <= t < n implies {
            let upc = (#[trigger] post.threads[t]).pc;
            if upc < pcs.loop_hdr_pc as nat { tc_th_prologue_ok(ctx, post, g2, t) }
            else if upc < pcs.loop_exit_pc as nat { tc_th_persist_ok(ctx, post, g2, t) && tc_th_loop_ok(ctx, post, g2, t) }
            else { tc_th_persist_ok(ctx, post, g2, t) && tc_th_epi_ok(ctx, post, g2, t) }
        } by {
            touch(pre.threads[t]);
            assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_loop_ok(ctx, pre, g, t));
        }
    }
}

/// `BarSync` at `vt_bar_pre_pc == Some(after_s1_pc)` (`n_wgs == 2`):
/// resets `g.vt`, proves full `V_T` writability, and preserves `tc_cta_inv && tc_wgmma_local_inv`.
pub proof fn lemma_hopper_step_vt_bar_pre(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma, ctx.geo().n_wgs == 2,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == ctx.plan.pcs.after_s1_pc as nat,
    ensures
        cta_step(&ctx.s, &ctx.l, &ctx.inp, ctx.svc, ctx.c, ctx.place(), ctx.lines(), ctx.members(), pre, res.0),
        ({
            let n = ctx.n_threads();
            let pc = ctx.plan.pcs.after_s1_pc as nat;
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
    hide(tma_swizzle_addr);
    hide(tc_swz_half_addr);
    hide(tc_s1_desc_regs_ok);
    hide(tc_hopper_s2_pending_ok);
    lemma_hopper_pcs_order(ctx);
    lemma_hopper_ctx_basics(ctx);
    lemma_hopper_regs_disjoint(ctx);
    lemma_extract_vt_valid(ctx);
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let pc = ctx.plan.pcs.after_s1_pc as nat;
    assert(cta_state_shapes(pre, n) && (forall|t: int| 0 <= t < n ==> {
        (#[trigger] g.th[t]).iter == g.th[0].iter && pre.bar_epoch[t] == pre.bar_epoch[0]
            && pre.block_branch_history[t] == pre.block_branch_history[0]
    })) by {
        reveal(tc_inv_shapes);
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[0]);
        assert forall|t: int| 0 <= t < n implies (#[trigger] g.th[t]).iter == g.th[0].iter
            && pre.bar_epoch[t] == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0] by {
            touch(pre.threads[t]);
            touch(pre.bar_epoch[t]);
            assert(pre.bar_epoch[t] == pre.bar_epoch[0]);
            assert(pre.bar_epoch[t] == tc_bar_epoch_of(ctx, g.th[t].iter, pc));
            assert(pre.bar_epoch[0] == tc_bar_epoch_of(ctx, g.th[0].iter, pc));
            if geo.n_wgs == 2 {
                assert(tc_loop_bars_per_iter(geo) == 2);
                assert(g.th[t].iter * tc_loop_bars_per_iter(geo) == 2 * g.th[t].iter) by (nonlinear_arith) requires tc_loop_bars_per_iter(geo) == 2;
                assert(g.th[0].iter * tc_loop_bars_per_iter(geo) == 2 * g.th[0].iter) by (nonlinear_arith) requires tc_loop_bars_per_iter(geo) == 2;
            }
        }
    }
    assert forall|t: int| #![trigger pre.threads[t]] #![trigger pre.bar_epoch[t]] #![trigger pre.block_branch_history[t]]
        0 <= t < n implies pre.threads[t].pc == pc && pre.bar_epoch[t] == pre.bar_epoch[0]
            && pre.block_branch_history[t] == pre.block_branch_history[0] by {
        touch(g.th[t]);
    }
    assert(g.vt.warps_done.len() == n / 32 && g.vt.fenced.len() == n) by { reveal(tc_inv_shapes); }
    let post = lemma_model_bar_sync(hopper_step_env(ctx), ctx.svc, ctx.c, pre, pc);
    let g2 = TcCtaGhost {
        vt: TcVtGhost { iter: g.th[0].iter, warps_done: Seq::new(8nat, |_: int| 0nat), fenced: Seq::new(256nat, |_: int| false), ready: false },
        ..g
    };
    lemma_vt_bar_common_inv(ctx, pre, post, g, g2, pc);
    assert forall|t: int, a: int| 0 <= t < n && ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128 implies
        #[trigger] smem_byte_writable(post.vclock[t], post.tma_acquired[t], post, a, false) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[0]);
        assert(!pre.smem_unpublished_generic.dom().contains(a) && !pre.smem_tma_sync.dom().contains(a));
        lemma_hopper_arena_disjoint(ctx);
        lemma_hopper_bars_disjoint_arena(ctx);
        assert forall|mb: int| #[trigger] post.barriers.dom().contains(mb) implies !(mb <= a < mb + 8) by {
            reveal(tc_inv_barriers);
            if mb != ctx.q_bar_addr() {
                let si = choose|si: nat| si < geo.stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(si));
                touch(ctx.full_bar_addr(si));
            }
        }
        if pre.smem_last_write.dom().contains(a) {
            let (w, clk) = pre.smem_last_write[a];
            assert((w as int) < n && clk <= pre.vclock[w as int][w as int] && post.vclock[t][w as int] >= pre.vclock[w as int][w as int]);
        }
        if pre.smem_last_reads.dom().contains(a) {
            assert forall|r: nat| #[trigger] post.smem_last_reads[a].dom().contains(r) implies
                (r as int) < n && post.vclock[t][r as int] >= post.smem_last_reads[a][r] by {
                assert(pre.smem_last_reads[a].dom().contains(r));
                assert((r as int) < n && pre.smem_last_reads[a][r] <= pre.vclock[r as int][r as int]
                    && post.vclock[t][r as int] >= pre.vclock[r as int][r as int]);
            }
        }
    }
    lemma_hopper_smem_vt_reset(ctx, pre, post, g, g2);
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        reveal(tc_wgmma_local_inv);
        assert(g.q_phase is Ready) by {
            reveal(tc_inv_threads);
            assert(tc_th_persist_ok(ctx, pre, g, 0));
        }
        assert(pre.pending_stores.len() == 0) by { if pre.pending_stores.len() > 0 { touch(pre.pending_stores[0]); } }
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies
            tc_pending_load_ok(ctx, g2, #[trigger] post.pending_loads[i]) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies
            tc_pending_wgmma_ok(ctx, g2, #[trigger] post.pending_wgmmas[pi]) by {
            let pw = post.pending_wgmmas[pi];
            let wg = pw.warpgroup as int;
            assert(tc_pending_wgmma_ok(ctx, g, pw) && 0 <= wg < 2 && tc_hopper_wg_ok(ctx, pre, g, wg));
            touch(pre.threads[128 * wg + 0]);
            let wgc = tc_wgmma_ops_per_iter(geo);
            let sub0 = tc_wg_sub_epoch(ctx, pc);
            assert((g.th[128 * wg].iter as int) * (wgc as int) == (wgc as int) * (g.th[128 * wg].iter as int)) by (nonlinear_arith);
            lemma_mod_multiples_vanish(g.th[128 * wg].iter as int, sub0 as int, wgc as int);
            lemma_small_mod(sub0, wgc);
            lemma_filter_elem_in(pre.pending_wgmmas, wg as nat, pi);
            let wgp = wg_pending(pre.pending_wgmmas, wg as nat);
            let k = choose|k: int| 0 <= k < wgp.len() && wgp[k] == pw;
            touch(wgp[k]);
            lemma_regf32_seq_set_contains(ctx.plan.lp.s_regs@, 0);
            assert(pw.d_reg_ids != regf32_seq_set(ctx.plan.regs.o_regs@)) by {
                reveal(tc_regs_disjoint);
                if pw.d_reg_ids == regf32_seq_set(ctx.plan.regs.o_regs@) {
                    let oi = lemma_regf32_seq_set_in(ctx.plan.regs.o_regs@, ctx.plan.lp.s_regs@[0].id);
                    touch(ctx.plan.regs.o_regs@[oi]);
                    touch(ctx.plan.lp.s_regs@[0]);
                }
            }
        }
    }
    assert(tc_wgmma_local_inv(ctx, post, g2)) by {
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[0]);
        assert(vt_strip_pc(ctx, 0) > ctx.plan.lp.vt_start_pc as int);
        assert forall|t: int| 0 <= t < n implies (#[trigger] post.threads[t]).pc == ctx.plan.lp.vt_start_pc as nat by { touch(pre.threads[t]); }
        assert forall|gw: int| 0 <= gw < 8 implies (#[trigger] g2.vt.warps_done[gw]) == 0nat
            && tc_vt_warp_epoch_of(ctx, post.threads[32 * gw].pc) == 0nat
            && (forall|l: int| 0 <= l < 32 ==> tc_vt_warp_epoch_of(ctx, (#[trigger] post.threads[32 * gw + l]).pc) == 0nat) by {
            touch(pre.threads[32 * gw]);
            assert forall|l: int| 0 <= l < 32 implies tc_vt_warp_epoch_of(ctx, (#[trigger] post.threads[32 * gw + l]).pc) == 0nat by {
                touch(pre.threads[32 * gw + l]);
            }
        }
        assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies {
                let gw = (d / 16) / tc_vt_spw(geo);
                g2.vt.warps_done[gw] == 0nat
                    && !post.smem_unpublished_generic.dom().contains(tc_swz_half_addr(ctx.vt_base(), d, j))
                    && !post.smem_unpublished_generic.dom().contains(tc_swz_half_addr(ctx.vt_base(), d, j) + 1)
            } by {
            lemma_vt_cell_in_span(ctx, d, j);
            let gw = (d / 16) / tc_vt_spw(geo);
            assert(0 <= gw < 8 && g2.vt.warps_done[gw] == 0nat);
        }
        lemma_vt_wg_frame(ctx, pre, post, g, g2);
    }
    (post, g2)
}

/// `BarSync` at `vt_bar_post_pc`: publishes `V_T` (`g2.vt.ready = true`) to all CTA threads.
proof fn lemma_vt_bar_post_smem(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == ctx.plan.lp.vt_bar_post_pc as nat,
        g2 == (TcCtaGhost { vt: TcVtGhost { ready: true, ..g.vt }, ..g }),
        cta_state_shapes(post, ctx.n_threads()),
        post == (CtaState { threads: post.threads, vclock: post.vclock, tma_acquired: post.tma_acquired, bar_epoch: post.bar_epoch, ..pre }),
        forall|t: int, u: int, v: int| 0 <= t < ctx.n_threads() && 0 <= u < ctx.n_threads() && 0 <= v < ctx.n_threads() ==> post.vclock[t][v] >= pre.vclock[u][v],
        forall|t: int, mb: int| 0 <= t < ctx.n_threads() && #[trigger] pre.tma_acquired[t].dom().contains(mb) ==>
            post.tma_acquired[t].dom().contains(mb) && post.tma_acquired[t][mb] >= pre.tma_acquired[t][mb],
        forall|gw: int| 0 <= gw < ctx.n_threads() / 32 ==> g.vt.warps_done[gw] == (4 * tc_vt_spw(ctx.geo())) as nat,
        forall|t: int| 0 <= t < ctx.n_threads() ==> g.vt.fenced[t],
    ensures
        tc_inv_smem(ctx, post, g2),
        forall|a: int| ctx.vt_base() <= a < ctx.vt_base() + (ctx.geo().feat_dim as int) * 128 ==>
            !#[trigger] post.smem_unpublished_generic.dom().contains(a),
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
    assert forall|a: int| ctx.vt_base() <= a < ctx.vt_base() + (geo.feat_dim as int) * 128 implies
        !(#[trigger] post.smem_unpublished_generic.dom().contains(a))
        && (forall|t: int| 0 <= t < n ==> #[trigger] smem_byte_readable(post.vclock[t], post.tma_acquired[t], post, a, true)) by {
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
        assert(!post.smem_unpublished_generic.dom().contains(a) && !post.smem_tma_sync.dom().contains(a));
        assert forall|t: int| 0 <= t < n implies #[trigger] smem_byte_readable(post.vclock[t], post.tma_acquired[t], post, a, true) by {
            if post.smem_last_write.dom().contains(a) {
                let (w, clk) = pre.smem_last_write[a];
                assert((w as int) < n && clk <= pre.vclock[w as int][w as int] && post.vclock[t][w as int] >= pre.vclock[w as int][w as int]);
            }
        }
    }
    assert(tc_inv_smem(ctx, post, g2)) by {
        let mid = CtaState { threads: pre.threads, ..post };
        assert(cta_state_shapes(mid, n)) by { reveal(tc_inv_shapes); }
        lemma_hopper_vclock_mono_smem(ctx, pre, mid, g);
        lemma_smem_parts(ctx, mid, g);
        lemma_smem_parts(ctx, post, g2);
        lemma_vt_active(ctx, pre, g, 0);
        lemma_vt_input_tiles(ctx, mid, post, g);
        reveal(spec_smem_write_observed);
        assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies {
                let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
                forall|t: int| 0 <= t < n && #[trigger] post.threads[t].pc > pc && g2.th[t].iter == g2.vt.iter ==>
                    smem_byte_readable(post.vclock[t], post.tma_acquired[t], post, phys, true)
                    && smem_byte_readable(post.vclock[t], post.tma_acquired[t], post, phys + 1, true)
            } by {
            lemma_vt_cell_in_span(ctx, d, j);
            let p = tc_swz_half_addr(ctx.vt_base(), d, j);
            touch(post.smem_unpublished_generic.dom().contains(p));
            touch(post.smem_unpublished_generic.dom().contains(p + 1));
            touch(g.vt.warps_done[(d / 16) / tc_vt_spw(geo)]);
        }
        assert forall|d: int, j: int| #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies hopper_vt_cell(ctx, post, g2, d, j) by {
            let p = tc_swz_half_addr(ctx.vt_base(), d, j);
            touch(p);
            assert(hopper_vt_cell(ctx, mid, g, d, j));
            let gw = (d / 16) / tc_vt_spw(geo);
            assert(0 <= gw < n / 32 && g.vt.warps_done[gw] == 4 * tc_vt_spw(geo));
        }
    }
}

pub proof fn lemma_hopper_step_vt_bar_post(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (res: (CtaState, TcCtaGhost))
    requires
        ctx.wf(), ctx.geo().backend == TcBackend::Wgmma,
        tc_cta_inv(ctx, pre, g), tc_wgmma_local_inv(ctx, pre, g),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == ctx.plan.lp.vt_bar_post_pc as nat,
    ensures
        cta_step(&ctx.s, &ctx.l, &ctx.inp, ctx.svc, ctx.c, ctx.place(), ctx.lines(), ctx.members(), pre, res.0),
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
    assert(cta_state_shapes(pre, n) && (forall|t: int| 0 <= t < n ==> {
        (#[trigger] g.th[t]).iter == g.vt.iter && g.vt.fenced[t]
            && pre.bar_epoch[t] == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0]
    }) && (forall|gw: int| 0 <= gw < (n / 32) as int ==> g.vt.warps_done[gw] == (4 * tc_vt_spw(geo)) as nat)) by {
        reveal(tc_inv_shapes);
        reveal(tc_wgmma_local_inv);
        touch(pre.threads[0]);
        assert forall|t: int| 0 <= t < n implies (#[trigger] g.th[t]).iter == g.vt.iter && g.vt.fenced[t]
            && pre.bar_epoch[t] == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0] by {
            touch(pre.threads[t]);
            touch(pre.bar_epoch[t]);
            assert(pre.bar_epoch[t] == pre.bar_epoch[0]);
            assert(pre.bar_epoch[t] == tc_bar_epoch_of(ctx, g.th[t].iter, pc));
            assert(pre.bar_epoch[0] == tc_bar_epoch_of(ctx, g.th[0].iter, pc));
            if geo.n_wgs == 2 {
                assert(tc_loop_bars_per_iter(geo) == 2);
                assert(g.th[t].iter * tc_loop_bars_per_iter(geo) == 2 * g.th[t].iter) by (nonlinear_arith) requires tc_loop_bars_per_iter(geo) == 2;
                assert(g.th[0].iter * tc_loop_bars_per_iter(geo) == 2 * g.th[0].iter) by (nonlinear_arith) requires tc_loop_bars_per_iter(geo) == 2;
            }
        }
        assert forall|gw: int| 0 <= gw < (n / 32) as int implies g.vt.warps_done[gw] == (4 * tc_vt_spw(geo)) as nat by {
            touch(g.vt.warps_done[gw]);
            touch(pre.threads[32 * gw]);
        }
    }
    assert forall|t: int| #![trigger pre.threads[t]] #![trigger pre.bar_epoch[t]] #![trigger pre.block_branch_history[t]]
        0 <= t < n implies pre.threads[t].pc == pc && pre.bar_epoch[t] == pre.bar_epoch[0]
            && pre.block_branch_history[t] == pre.block_branch_history[0] by {
        touch(g.th[t]);
    }
    assert(g.vt.warps_done.len() == n / 32 && g.vt.fenced.len() == n) by { reveal(tc_inv_shapes); }
    let post = lemma_model_bar_sync(hopper_step_env(ctx), ctx.svc, ctx.c, pre, pc);
    let g2 = TcCtaGhost { vt: TcVtGhost { ready: true, ..g.vt }, ..g };
    lemma_vt_bar_common_inv(ctx, pre, post, g, g2, pc);
    assert forall|t: int| 0 <= t < n implies #[trigger] g.vt.fenced[t] by { touch(g.th[t]); }
    lemma_vt_bar_post_smem(ctx, pre, post, g, g2);
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies
            tc_pending_load_ok(ctx, g2, #[trigger] post.pending_loads[i]) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies
            tc_pending_wgmma_ok(ctx, g2, #[trigger] post.pending_wgmmas[pi]) by {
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
