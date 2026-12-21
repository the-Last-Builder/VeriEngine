//! Shared thread, barrier and memory frames for register and branch instructions.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_sym_aux::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Preserve `tc_inv_threads` across a single ring step (including exit to `loop_exit_pc`).
pub(super) proof fn lemma_ring_threads(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g) && tc_inv_threads(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        g2.q_phase == g.q_phase && g2.epi == g.epi && g2.row_scores == g.row_scores,
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        forall|si: nat|
            si < ctx.geo().stages && (#[trigger] g.slots[si as int]) is Readable
                ==> g2.slots[si as int] == g.slots[si as int],
        post.global_ideal == pre.global_ideal && post.ideal_regs[t] == pre.ideal_regs[t],
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u]
                && post.ideal_regs[u] == pre.ideal_regs[u] && post.packed_regs[u]
                == pre.packed_regs[u] && g2.th[u] == g.th[u],
        ctx.plan.pcs.loop_hdr_pc as nat <= pre.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat,
        if post.threads[t].pc < ctx.plan.pcs.loop_exit_pc as nat {
            post.threads[t].pc >= ctx.plan.pcs.loop_hdr_pc as nat && tc_th_persist_ok(
                ctx,
                post,
                g2,
                t,
            ) && tc_th_loop_ok(ctx, post, g2, t)
        } else {
            post.threads[t].pc == ctx.plan.pcs.loop_exit_pc as nat && tc_th_persist_ok(
                ctx,
                post,
                g2,
                t,
            ) && tc_th_epi_ok(ctx, post, g2, t)
        },
    ensures
        tc_inv_threads(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_ring_layout(ctx);
    lemma_ring_limit(ctx);
    reveal(tc_inv_threads);
    reveal(tc_inv_shapes);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        let upc = (#[trigger] post.threads[u]).pc;
        if upc < ctx.plan.pcs.loop_hdr_pc as nat {
            tc_th_prologue_ok(ctx, post, g2, u)
        } else if upc < ctx.plan.pcs.loop_exit_pc as nat {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_loop_ok(ctx, post, g2, u)
        } else {
            tc_th_persist_ok(ctx, post, g2, u) && tc_th_epi_ok(ctx, post, g2, u)
        }
    } by {
        if u != t {
            lemma_tc_th_unchanged_ok(ctx, pre, post, g, g2, u);
        }
    }
}

pub open spec fn tc_ring_pc(p: TcPcs, pc: nat) -> bool {
    p.loop_hdr_pc as nat <= pc < p.stage1_pc as nat || p.advance_pc as nat <= pc
        < p.loop_exit_pc as nat
}

pub open spec fn tc_ring_lane(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> bool {
    &&& ctx.wf() && tc_cta_inv(ctx, pre, g) && tc_ring_local_inv(ctx, pre, g)
    &&& 0 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads()
    &&& tc_ring_pc(ctx.plan.pcs, pre.threads[t].pc)
    &&& (forall|i: int|
        0 <= i < pre.pending_wgmmas.len() ==> (#[trigger] pre.pending_wgmmas[i]).warpgroup != (t
            / 128) as nat)
}

/// Facts for a single register instruction, without unfolding the numerical invariant.
pub(super) proof fn lemma_ring_inputs(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_ring_lane(ctx, pre, g, t),
    ensures
        cta_state_shapes(pre, ctx.n_threads()),
        ctx.members().len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads(),
        g.slots.len() == ctx.geo().stages,
        tc_ring_scratch_ok(ctx, pre, g, t),
        tc_th_loop_ok(ctx, pre, g, t),
        tc_th_persist_ok(ctx, pre, g, t),
        spec_state_well_formed(pre.threads[t]),
        spec_state_reg_counts_match(pre.threads[t], &ctx.p),
        ctx.geo().backend == TcBackend::Wgmma ==> g.vt.iter < ctx.num_iters(),
        pre.threads[t].pc < ctx.lines().len(),
        g.th[t].iter <= ctx.num_iters(),
        g.th[t].slot_laps.len() == ctx.geo().stages,
        g.th[t].empty_laps.len() == ctx.geo().stages,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            ctx.lines()[pre.threads[t].pc as int]->Inst_inst,
        ),
{
    lemma_ring_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_ring_local_inv);
}

pub open spec fn tc_ring_unique(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int) -> bool {
    let env = tc_step_env(ctx);
    &&& env.step_single(pre, post, t)
    &&& (forall|q: CtaState| #[trigger] env.step_single(pre, q, t) ==> q == post)
}

/// The history for a conditional header branch changes only in the scopes it controls.
pub open spec fn tc_ring_history(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let pc = st.threads[t].pc;
    let it = g.th[t].iter;
    &&& st.block_branch_history[t] == tc_hist_of(ctx, it, pc, CollectiveScope::Block)
    &&& st.warp_branch_history[t] == tc_hist_of(ctx, it, pc, CollectiveScope::Warp)
    &&& st.wg_branch_history[t] == tc_hist_of(ctx, it, pc, CollectiveScope::Warpgroup)
}

pub(super) proof fn lemma_ring_pure(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        cta_pure_frame(pre, post, t),
        tc_ring_pc(ctx.plan.pcs, pre.threads[t].pc),
        ctx.plan.pcs.loop_hdr_pc as nat <= post.threads[t].pc <= ctx.plan.pcs.loop_exit_pc as nat,
        tc_ring_history(ctx, post, g2, t),
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> #[trigger] post.block_branch_history[u]
                == pre.block_branch_history[u] && post.warp_branch_history[u]
                == pre.warp_branch_history[u] && post.wg_branch_history[u]
                == pre.wg_branch_history[u],
        post.threads[t].mem == pre.threads[t].mem,
        spec_state_well_formed(post.threads[t]),
        spec_state_reg_counts_match(post.threads[t], &ctx.p),
        if pre.threads[t].pc == (ctx.plan.pcs.loop_latch_pc + 1) as nat {
            g2 == (TcCtaGhost {
                th: g.th.update(t, TcThreadGhost { iter: g.th[t].iter + 1, ..g.th[t] }),
                ..g
            }) && post.threads[t].pc == ctx.plan.pcs.loop_hdr_pc as nat && g.th[t].iter
                < ctx.num_iters()
        } else {
            g2 == g && (post.threads[t].pc == pre.threads[t].pc + 1 || (pre.threads[t].pc
                < ctx.plan.pcs.stage1_pc as nat && post.threads[t].pc
                <= ctx.plan.pcs.stage1_pc as nat) || (pre.threads[t].pc == (ctx.plan.pcs.loop_hdr_pc
                + 2) as nat && post.threads[t].pc == ctx.plan.pcs.loop_exit_pc as nat
                && g.th[t].iter == ctx.num_iters()))
        },
        ctx.geo().backend == TcBackend::Wgmma && post.threads[t].pc
            == ctx.plan.pcs.loop_exit_pc as nat ==> g.vt.iter != ctx.num_iters(),
    ensures
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_inv_shapes);
    assert(g.th.len() == ctx.n_threads());
    let i = g.th[t].iter;
    let p = ctx.plan.pcs;
    let a = pre.threads[t].pc;
    let b = post.threads[t].pc;
    if a >= p.advance_pc as nat {
        assert(tc_bar_epoch_of(ctx, i, a) == 1 + (i + 1) * tc_loop_bars_per_iter(ctx.geo())) by {
            if ctx.geo().backend == TcBackend::Wgmma {
                if ctx.geo().n_wgs == 2 {
                    assert(tc_loop_bars_per_iter(ctx.geo()) == 2);
                } else {
                    assert(tc_loop_bars_per_iter(ctx.geo()) == 1);
                }
            }
        }
        if a == (p.loop_latch_pc + 1) as nat {
            assert(g2.th[t].iter == i + 1);
        } else {
            assert(b < p.loop_exit_pc as nat);
        }
    } else {
        assert(b <= p.stage1_pc as nat || (b == p.loop_exit_pc as nat && i == ctx.num_iters()));
    }
    assert(tc_bar_epoch_of(ctx, g2.th[t].iter, post.threads[t].pc) == tc_bar_epoch_of(
        ctx,
        g.th[t].iter,
        pre.threads[t].pc,
    )) by {
        if ctx.geo().backend == TcBackend::Wgmma {
            if ctx.geo().n_wgs == 2 {
                assert(tc_loop_bars_per_iter(ctx.geo()) == 2);
            } else {
                assert(tc_loop_bars_per_iter(ctx.geo()) == 1);
            }
        }
    }
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let n_tiles = (geo.n_wgs * geo.d_halves) as nat;
    assert forall|u: int| #![trigger post.threads[u]] 0 <= u < n implies {
        let th = post.threads[u];
        let gt = g2.th[u];
        &&& th.pc < ctx.lines().len()
        &&& spec_state_well_formed(th)
        &&& spec_state_reg_counts_match(th, &ctx.p)
        &&& gt.iter <= ctx.num_iters()
        &&& gt.slot_laps.len() == geo.stages as nat && gt.empty_laps.len() == geo.stages as nat
        &&& gt.s1_dots.len() == geo.s_reg_count() && gt.s_scaled.len() == geo.s_reg_count()
        &&& gt.p_f32.len() == geo.s_reg_count() && gt.p_bf16.len() == geo.s_reg_count()
        &&& gt.o_acc.len() == geo.o_reg_count() && gt.o_tile.len() == geo.o_reg_count()
        &&& gt.o_norm_f32.len() == geo.o_reg_count() && gt.o_out_bf16.len() == geo.o_reg_count()
        &&& post.bar_epoch[u] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
        &&& post.block_branch_history[u] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Block)
        &&& post.warp_branch_history[u] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warp)
        &&& post.wg_branch_history[u] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warpgroup)
        &&& (u > 0 ==> th.mem == ctx.mem)
        &&& (u == 0 && (forall|ti: int| 0 <= ti < n_tiles ==> !#[trigger] g2.epi.store_retired[ti])
            ==> th.mem == ctx.mem)
    } by {
        assert(pre.threads[u].pc < ctx.lines().len());
        if u != t {
            assert(post.block_branch_history[u] == pre.block_branch_history[u]);
            assert(g2.th[u] == g.th[u]);
        }
    }
    assert(tc_inv_shapes(ctx, post, g2));
    lemma_tc_barriers_cong(ctx, pre, post, g, g2);
    lemma_tc_smem_cong(ctx, pre, post, g, g2);
    lemma_tc_pending_cong(ctx, pre, post, g, g2);
    lemma_tc_events_cong(ctx, pre, post, g, g2);
}

pub(super) proof fn lemma_ring_history_pre(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_inv_shapes(ctx, pre, g),
        0 <= t < ctx.n_threads(),
    ensures
        tc_ring_history(ctx, pre, g, t),
{
    reveal(tc_inv_shapes);
}

} // verus!
