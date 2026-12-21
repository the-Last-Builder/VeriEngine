//! Common frame for store issue, service, commit, wait and return.
use super::cta_ctx::*;
use super::cta_epi_frame::*;
use super::cta_epi_geom::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_smem::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::expr::*;
use vstd::prelude::*;

verus! {

pub open spec fn epi_tail(ctx: TcCtaCtx, pre: CtaState, post: CtaState) -> bool {
    let n = ctx.n_threads();
    &&& cta_state_shapes(post, n)
    &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
    &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
        == pre.smem_unpublished_generic
    &&& post.smem_last_reads == pre.smem_last_reads && post.smem_last_write == pre.smem_last_write
    &&& post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
        == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
        == pre.barrier_phase_tma
    &&& post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor
    &&& post.pending_loads == pre.pending_loads && post.pending_wgmmas == pre.pending_wgmmas
    &&& post.wg_reg_cap == pre.wg_reg_cap && post.bar_epoch == pre.bar_epoch
    &&& post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
        == pre.wg_branch_history
    &&& post.block_branch_history == pre.block_branch_history
    &&& (forall|t: int, u: int|
        0 <= t < n && 0 <= u < n ==> #[trigger] post.vclock[t][u] >= pre.vclock[t][u])
}

pub open spec fn epi_ghost_tail(g: TcCtaGhost, g2: TcCtaGhost) -> bool {
    &&& g2 == (TcCtaGhost { epi: g2.epi, ..g })
    &&& g2.epi.warps_done == g.epi.warps_done && g2.epi.fenced == g.epi.fenced && g2.epi.bar1_done
    &&& g2.epi.store_read.len() == g.epi.store_read.len() && g2.epi.store_retired.len()
        == g.epi.store_retired.len()
    &&& g2.epi.store_ev_base.len() == g.epi.store_ev_base.len()
}

#[verifier::rlimit(22)]
proof fn lemma_epi_tail_bytes(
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
        g.epi.bar1_done,
        epi_ghost_tail(g, g2),
        epi_tail(ctx, pre, post),
    ensures
        epi_bytes(ctx, post, g2),
        epi_cells(ctx, post, g2),
        post.smem_unpublished_generic.dom().is_empty(),
{
    hide(tma_swizzle_addr);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_smem);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    assert(g.q_phase is ReusedForO);
    lemma_epi_cells(ctx, pre, g);
    assert forall|a: int| !#[trigger] pre.smem_unpublished_generic.dom().contains(a) by {
        if pre.smem_unpublished_generic.dom().contains(a) {
            let t = pre.smem_unpublished_generic[a] as int;
            assert(t < ctx.n_threads() && g.epi.fenced[t]);
        }
    }
    assert(pre.smem_unpublished_generic.dom() =~= Set::<int>::empty());
    assert forall|a: int| epi_in_q(ctx, a) implies {
        &&& #[trigger] post.smem.dom().contains(a)
        &&& smem_byte_readable(post.vclock[0], post.tma_acquired[0], post, a, true)
        &&& post.smem_last_write.dom().contains(a) == epi_written(ctx, g2.epi, a)
        &&& (post.smem_last_write.dom().contains(a) ==> {
            let (w, clk) = post.smem_last_write[a];
            &&& !post.smem_tma_sync.dom().contains(a)
            &&& w < ctx.n_threads() && post.vclock[w as int][w as int] >= clk
            &&& 0 <= post.smem[a] < 256
        })
        &&& 0 <= post.smem[a] < 256
    } by {
        assert(pre.smem.dom().contains(a));
        if pre.smem_last_write.dom().contains(a) {
            let u = pre.smem_last_write[a].0 as int;
            assert(post.vclock[0][u] >= pre.vclock[0][u] && post.vclock[u][u] >= pre.vclock[u][u]);
        }
    }
    assert forall|w: int, d: int, r: int, c: int|
        0 <= w < ctx.geo().n_wgs && 0 <= d < ctx.geo().d_halves && 0 <= r < 64 && 0 <= c
            < 64 implies #[trigger] epi_cell(ctx, post, g2, (w, d, r, c)) by {
        let a = tc_swz_half_addr(ctx.q_tile_addr(w, d), r, c);
        let gw = 4 * w + r / 16;
        assert(tc_epi_st_ok(ctx, pre, g, 32 * gw));
        assert(pre.threads[32 * gw].pc > ctx.plan.pcs.epi_bar1_pc as nat);
        assert(epi_cell(ctx, pre, g, (w, d, r, c)));
        lemma_epi_written(ctx, g.epi, (w, d, r, c));
        assert(post.smem.dom().contains(a) && post.smem.dom().contains(a + 1));
    }
}

pub proof fn lemma_epi_tail(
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
        g.epi.bar1_done,
        epi_ghost_tail(g, g2),
        epi_tail(ctx, pre, post),
        tc_inv_pending(ctx, post, g2),
        epi_queue(ctx, post, g2),
        tc_epi_store_ok(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> {
                let x = (#[trigger] pre.threads[t]).pc;
                let y = post.threads[t].pc;
                &&& x <= y <= ctx.plan.pcs.ret_pc as nat
                &&& (t > 0 ==> !((ctx.plan.pcs.epi_store_if_pc as nat) < y
                    < ctx.plan.epi.store_end_pc as nat))
                &&& epi_regs(ctx, pre, post, t)
                &&& (t > 0 ==> post.threads[t].mem == pre.threads[t].mem)
            },
        (post.threads[0].mem == pre.threads[0].mem && g2.epi.store_retired == g.epi.store_retired)
            || (exists|i: int|
            0 <= i < g2.epi.store_retired.len() && #[trigger] g2.epi.store_retired[i]),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
{
    hide(tma_swizzle_addr);
    lemma_epi_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_epi_local_inv);
    lemma_epi_clock(pre, post);
    lemma_epi_tail_bytes(ctx, pre, post, g, g2);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies #[trigger] tc_epi_st_ok(
        ctx,
        post,
        g2,
        t,
    ) by {
        assert(tc_epi_st_ok(ctx, pre, g, t));
        assert(pre.threads[t].pc > ctx.plan.pcs.epi_bar1_pc as nat);
    }
    lemma_epi_control(ctx, pre, post, g, g2);
    lemma_epi_smem(ctx, pre, post, g, g2);
}

pub proof fn lemma_epi_async(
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
        g.epi.bar1_done,
        epi_ghost_tail(g, g2),
        epi_tail(ctx, pre, post),
        tc_inv_pending(ctx, post, g2),
        epi_queue(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
        pre.pending_stores.len() > 0,
        g2.epi.stores_committed == g.epi.stores_committed,
        g2.epi.stores_issued == g.epi.stores_issued,
        post.ideal_regs == pre.ideal_regs,
        spec_mem_well_formed(post.threads[0].mem),
        post.threads[0] == (ThreadState { mem: post.threads[0].mem, ..pre.threads[0] }),
        forall|t: int| 0 < t < ctx.n_threads() ==> (#[trigger] post.threads[t]) == pre.threads[t],
        (post.threads[0].mem == pre.threads[0].mem && g2.epi.store_retired == g.epi.store_retired)
            || (exists|i: int|
            0 <= i < g2.epi.store_retired.len() && #[trigger] g2.epi.store_retired[i]),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
{
    lemma_epi_layout(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_epi_local_inv);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let x = (#[trigger] pre.threads[t]).pc;
        &&& x == post.threads[t].pc && x <= ctx.plan.pcs.ret_pc as nat && epi_regs(
            ctx,
            pre,
            post,
            t,
        )
        &&& (t > 0 ==> !((ctx.plan.pcs.epi_store_if_pc as nat) < x
            < ctx.plan.epi.store_end_pc as nat))
    } by {
        assert(tc_th_epi_ok(ctx, pre, g, t));
    }
    assert(tc_epi_store_ok(ctx, post, g2));
    lemma_epi_tail(ctx, pre, post, g, g2);
}

} // verus!
