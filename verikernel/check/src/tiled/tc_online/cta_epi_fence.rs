//! Publication clocks for generic shared writes.
use super::cta_ctx::*;
use super::cta_epi_bar::*;
use super::cta_epi_frame::*;
use super::cta_epi_geom::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_smem::*;
use super::cta_epi_st_plan::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_vt_sync_model::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_epi_stage_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        g.q_phase is ReusedForO,
        !g.epi.bar1_done,
        epi_clock(pre, post),
        g2.q_phase == g.q_phase,
        g2.th == g.th,
        g2.slots == g.slots,
        g2.vt == g.vt,
        g2.row_scores == g.row_scores,
        g2.epi == (TcEpiGhost { warps_done: g2.epi.warps_done, fenced: g2.epi.fenced, ..g.epi }),
        g2.epi.warps_done.len() == g.epi.warps_done.len(),
        g2.epi.fenced.len() == g.epi.fenced.len(),
        pre.events == post.events,
        pre.global_ideal == post.global_ideal,
        pre.pending_loads == post.pending_loads,
        pre.pending_wgmmas == post.pending_wgmmas,
        pre.pending_stores == post.pending_stores,
        pre.next_bulk_group == post.next_bulk_group,
        post.bar_epoch == pre.bar_epoch,
        post.wg_reg_cap == pre.wg_reg_cap,
        post.block_branch_history == pre.block_branch_history,
        post.warp_branch_history == pre.warp_branch_history,
        post.wg_branch_history == pre.wg_branch_history,
        post.ideal_regs == pre.ideal_regs,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> {
                let a = #[trigger] pre.threads[t];
                let b = post.threads[t];
                &&& b == spec_with_pc(a, b.pc)
                &&& (b.pc == a.pc || (ctx.plan.pcs.epi_st_pc as nat <= a.pc
                    <= ctx.plan.pcs.epi_fence_pc as nat && b.pc == a.pc + 1))
                &&& g2.epi.fenced[t] == (b.pc > ctx.plan.pcs.epi_fence_pc as nat)
                &&& tc_epi_st_ok(ctx, post, g2, t)
            },
        epi_cells(ctx, post, g2),
        epi_bytes(ctx, post, g2),
        epi_other(ctx, pre, post),
        forall|a: int| #[trigger]
            post.smem_unpublished_generic.dom().contains(a) ==> {
                let o = post.smem_unpublished_generic[a] as int;
                &&& o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
                    && spec_smem_write_observed(post, o, a)
            },
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
{
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let pc = (#[trigger] post.threads[t]).pc;
        &&& pc > ctx.plan.pcs.epi_bar0_pc as nat && pc <= ctx.plan.pcs.epi_bar1_pc as nat
        &&& epi_regs(ctx, pre, post, t)
    } by {
        assert(tc_th_epi_ok(ctx, pre, g, t));
        assert(pre.threads[t].pc > ctx.plan.pcs.epi_bar0_pc as nat);
    }
    lemma_epi_before_store(ctx, pre, g);
    assert(tc_epi_store_ok(ctx, post, g2));
    assert(epi_queue(ctx, post, g2));
    lemma_epi_control(ctx, pre, post, g, g2);
    lemma_epi_smem(ctx, pre, post, g, g2);
    lemma_epi_events(ctx, pre, post, g, g2);
    reveal(tc_inv_pending);
}

spec fn epi_after_fence(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, a: int) -> bool {
    &&& st.smem.dom().contains(a)
    &&& st.smem_last_write.dom().contains(a) == epi_written(ctx, g.epi, a)
    &&& (st.smem_last_write.dom().contains(a) ==> {
        let (w, clk) = st.smem_last_write[a];
        &&& !st.smem_tma_sync.dom().contains(a)
        &&& w < ctx.n_threads() && st.vclock[w as int][w as int] >= clk
        &&& 0 <= st.smem[a] < 256
    })
}

proof fn lemma_epi_unpublished(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        epi_drained(ctx, st, g),
        !g.epi.bar1_done,
        forall|a: int| #[trigger]
            st.smem_unpublished_generic.dom().contains(a) ==> ctx.arena_base() <= a
                < ctx.arena_base() + ctx.geo().q_bytes
                && !g.epi.fenced[st.smem_unpublished_generic[a] as int],
        forall|a: int| epi_in_q(ctx, a) ==> #[trigger] epi_after_fence(ctx, st, g, a),
    ensures
        epi_bytes(ctx, st, g),
{
    hide(tma_swizzle_addr);
    assert forall|a: int| ctx.arena_base() <= a < ctx.arena_base() + ctx.geo().q_bytes implies {
        &&& #[trigger] st.smem.dom().contains(a)
        &&& st.smem_last_write.dom().contains(a) == epi_written(ctx, g.epi, a)
        &&& (st.smem_last_write.dom().contains(a) ==> {
            let (w, clk) = st.smem_last_write[a];
            &&& !st.smem_tma_sync.dom().contains(a)
            &&& w < ctx.n_threads() && st.vclock[w as int][w as int] >= clk
            &&& 0 <= st.smem[a] < 256
        })
    } by {
        assert(epi_after_fence(ctx, st, g, a));
    }
}

#[verifier::rlimit(20)]
proof fn lemma_epi_fence_bytes(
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
        tc_epi_local_inv(ctx, pre, g),
        g.q_phase is ReusedForO,
        !g.epi.bar1_done,
        epi_clock(pre, post),
        0 <= t < ctx.n_threads(),
        g2 == (TcCtaGhost {
            epi: TcEpiGhost { fenced: g.epi.fenced.update(t, true), ..g.epi },
            ..g
        }),
        post.smem == pre.smem,
        post.smem_ideal == pre.smem_ideal,
        post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync,
        post.pending_loads == pre.pending_loads,
        post.pending_wgmmas == pre.pending_wgmmas,
        post.smem_unpublished_generic == spec_fence_next_unpub(pre, t),
        post.smem_last_write == spec_fence_next_last_write(pre, t, pre.vclock[t][t] + 1),
        post.vclock[t][t] == pre.vclock[t][t] + 1,
    ensures
        epi_cells(ctx, post, g2),
        epi_bytes(ctx, post, g2),
        epi_other(ctx, pre, post),
        forall|a: int| #[trigger]
            post.smem_unpublished_generic.dom().contains(a) ==> {
                let o = post.smem_unpublished_generic[a] as int;
                &&& o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
                    && spec_smem_write_observed(post, o, a)
            },
{
    hide(tma_swizzle_addr);
    hide(smem_byte_writable);
    reveal(tc_inv_shapes);
    reveal(tc_inv_smem);
    reveal(tc_epi_local_inv);
    reveal(spec_fence_next_unpub);
    reveal(spec_fence_next_last_write);
    reveal(spec_smem_write_observed);
    assert(post.smem_last_write.dom() =~= pre.smem_last_write.dom());
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        &&& epi_in_q(ctx, a) && !g2.epi.fenced[o]
        &&& o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
            && spec_smem_write_observed(post, o, a)
    } by {
        let o = pre.smem_unpublished_generic[a] as int;
        assert(pre.smem_unpublished_generic.dom().contains(a));
        assert(o != t);
        let w = pre.smem_last_write[a].0 as int;
        assert(post.vclock[o][w] >= pre.vclock[o][w]);
    }
    assert forall|a: int|
        epi_in_q(ctx, a) && #[trigger] post.smem_last_write.dom().contains(a) implies {
        let (w, clk) = post.smem_last_write[a];
        &&& w < ctx.n_threads() && post.vclock[w as int][w as int] >= clk
            && !post.smem_tma_sync.dom().contains(a)
        &&& 0 <= post.smem[a] < 256
    } by {
        assert(pre.smem.dom().contains(a));
        let w = pre.smem_last_write[a].0 as int;
        assert(post.vclock[w][w] >= pre.vclock[w][w]);
    }
    assert(epi_drained(ctx, post, g2));
    assert forall|a: int| #[trigger]
        post.smem_unpublished_generic.dom().contains(a) implies ctx.arena_base() <= a
        < ctx.arena_base() + ctx.geo().q_bytes
        && !g2.epi.fenced[post.smem_unpublished_generic[a] as int] by {
        assert(epi_in_q(ctx, a));
    }
    assert(!g2.epi.bar1_done);
    assert forall|a: int| epi_in_q(ctx, a) implies #[trigger] epi_after_fence(ctx, post, g2, a) by {
        assert(pre.smem.dom().contains(a));
        assert(epi_written(ctx, g.epi, a) == epi_written(ctx, g2.epi, a));
        if post.smem_last_write.dom().contains(a) {
            let (w, clk) = post.smem_last_write[a];
            assert(post.vclock[w as int][w as int] >= clk);
        }
    }
    lemma_epi_unpublished(ctx, post, g2);
    lemma_epi_cells(ctx, pre, g);
    assert forall|w: int, d: int, r: int, c: int|
        0 <= w < ctx.geo().n_wgs && 0 <= d < ctx.geo().d_halves && 0 <= r < 64 && 0 <= c
            < 64 implies #[trigger] epi_cell(ctx, post, g2, (w, d, r, c)) by {
        lemma_epi_keep_cell(ctx, pre, post, g, g2, (w, d, r, c));
    }
}

pub proof fn lemma_epi_fence_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (res: (
    CtaState,
    TcCtaGhost,
))
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        pre.threads[t].pc == ctx.plan.pcs.epi_fence_pc as nat,
    ensures
        ({
            let (post, g2) = res;
            &&& tc_step_env(ctx).step_single(pre, post, t)
            &&& (forall|p: CtaState| #[trigger]
                tc_step_env(ctx).step_single(pre, p, t) ==> p == post)
            &&& tc_cta_inv(ctx, post, g2) && tc_epi_local_inv(ctx, post, g2)
            &&& post.threads[t].pc == pre.threads[t].pc + 1
            &&& post.pending_wgmmas == pre.pending_wgmmas
            &&& (forall|u: int|
                0 <= u < ctx.n_threads() && u != t ==> (#[trigger] post.threads[u])
                    == pre.threads[u])
            &&& g2 == (TcCtaGhost {
                epi: TcEpiGhost { fenced: g.epi.fenced.update(t, true), ..g.epi },
                ..g
            })
        }),
{
    hide(tma_swizzle_addr);
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(tc_th_loop_ok);
    hide(tc_epi_norm_ok);
    hide(epi_queue);
    hide(epi_cell);
    lemma_epi_geometry(ctx);
    lemma_epi_layout(ctx);
    lemma_epi_st_plan(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    assert(tc_th_epi_ok(ctx, pre, g, t));
    assert(!g.epi.bar1_done);
    let post = lemma_model_fence_proxy(tc_step_env(ctx), pre, t);
    let g2 = TcCtaGhost { epi: TcEpiGhost { fenced: g.epi.fenced.update(t, true), ..g.epi }, ..g };
    assert(cta_state_shapes(post, ctx.n_threads()));
    assert(exists|u: int|
        post.barrier_released == #[trigger] next_barrier_released(pre, u)
            && post.barrier_release_clock == next_barrier_release_clock(
            pre,
            u,
            pre.vclock[u][u] + 1,
        ));
    lemma_epi_clock(pre, post);
    lemma_epi_fence_bytes(ctx, pre, post, g, g2, t);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_epi_st_ok(
        ctx,
        post,
        g2,
        u,
    ) by {
        assert(tc_epi_st_ok(ctx, pre, g, u));
        if u != t {
            assert(pre.threads[u] == post.threads[u]);
            let ord = epi_st_ord(ctx, pre.threads[u].pc);
            assert forall|k: int| #[trigger]
                epi_pack(ctx, post, g2, u, ord, k) == epi_pack(ctx, pre, g, u, ord, k) by {}
        }
    }
    lemma_epi_stage_frame(ctx, pre, post, g, g2);
    (post, g2)
}

} // verus!
