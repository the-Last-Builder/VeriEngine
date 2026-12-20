//! Both block rendezvous, including the dedicated async-proxy publication step.
use super::cta_ctx::*;
use super::cta_ctx_math::*;
use super::cta_epi_frame::*;
use super::cta_epi_geom::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_publish::*;
use super::cta_epi_smem::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_vt_sync_model::*;
use super::plan_epi::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// The block branch of the model's CTA step.
pub open spec fn cta_step_block(ctx: TcCtaCtx, pre: CtaState, post: CtaState, pc: nat) -> bool {
    let n = ctx.members().len();
    let vc = vclock_join_range(pre.vclock, 0, n as int, n);
    let ac = tma_acq_join_range(pre.tma_acquired, 0, n as int);
    &&& pc < ctx.lines().len() && ctx.lines()[pc as int] == (FlatPtxLine::Inst {
        inst: KernelInst::BarSync,
    })
    &&& (forall|t: int|
        0 <= t < n ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t] == pre.bar_epoch[0]
            && pre.block_branch_history[t] == pre.block_branch_history[0])
    &&& post == (CtaState {
        threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
        vclock: Seq::new(n, |t: int| vclock_tick(vc, t)),
        tma_acquired: Seq::new(n, |_: int| ac),
        bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
        ..pre
    })
}

/// The reuse barrier consumes the last loop iteration's published data.
/// All slots are empty and any Hopper transpose belongs to a completed iteration.
pub open spec fn epi_entry(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> bool {
    &&& g.q_phase is Ready
    &&& epi_drained(ctx, pre, g)
    &&& pre.smem_unpublished_generic.dom().is_empty()
}

pub proof fn lemma_epi_before_store(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, st, g),
        tc_epi_local_inv(ctx, st, g),
        st.threads[0].pc <= ctx.plan.pcs.epi_bar1_pc as nat,
    ensures
        st.pending_stores.len() == 0,
        !g.epi.bar1_done,
        !g.epi.stores_committed,
        g.epi.stores_issued == 0,
        st.next_bulk_group == Map::empty(),
        forall|ti: int|
            0 <= ti < ctx.geo().n_wgs * ctx.geo().d_halves ==> !#[trigger] g.epi.store_retired[ti]
                && !g.epi.store_read[ti],
{
    lemma_epi_layout(ctx);
    reveal(tc_epi_local_inv);
    reveal(tc_inv_pending);
    assert forall|i: int|
        0 <= i < ctx.geo().n_wgs * ctx.geo().d_halves implies !#[trigger] g.epi.store_retired[i]
        && !g.epi.store_read[i] by {
        assert(epi_item(
            st.pending_stores,
            ctx.arena_base(),
            g.epi.stores_issued,
            g.epi.store_read,
            g.epi.store_retired,
            i,
        ));
    }
    if st.pending_stores.len() > 0 {
        assert(tc_pending_store_ok(ctx, g, st.pending_stores[0]));
    }
}

pub proof fn lemma_epi_bar0_byte(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    a: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        g.q_phase is Ready,
        epi_in_q(ctx, a),
        epi_clock(pre, post),
        post.smem == pre.smem,
        post.smem_tma_sync == pre.smem_tma_sync,
        post.smem_last_write == pre.smem_last_write,
        post.smem_last_reads == pre.smem_last_reads,
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc
                == ctx.plan.pcs.epi_bar0_pc as nat,
        forall|t: int, r: int|
            0 <= t < ctx.n_threads() && 0 <= r < ctx.n_threads() ==> #[trigger] post.vclock[t][r]
                >= pre.vclock[r][r],
    ensures
        post.smem.dom().contains(a),
        !post.smem_last_write.dom().contains(a),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> #[trigger] smem_byte_writable(
                post.vclock[t],
                post.tma_acquired[t],
                post,
                a,
                false,
            ),
{
    hide(tma_swizzle_addr);
    lemma_epi_layout(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_bar_addrs_disjoint(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_barriers);
    reveal(tc_inv_threads);
    reveal(tc_inv_smem);
    let (w, d, _, _, _) = lemma_epi_linear(ctx, a);
    assert(tc_q_tile_ok(ctx, pre, w, d));
    assert(pre.smem.dom().contains(a));
    assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies !(mb <= a < mb
        + 8) by {
        if mb != ctx.q_bar_addr() {
            let s = choose|s: nat|
                s < ctx.geo().stages && (mb == ctx.full_bar_addr(s) || mb == ctx.empty_bar_addr(s));
            assert(!spans_overlap(
                ctx.arena_base(),
                ctx.geo().arena_bytes as nat,
                ctx.full_bar_addr(s),
                8,
            ));
        }
    }
    assert forall|t: int| 0 <= t < ctx.n_threads() implies #[trigger] smem_byte_writable(
        post.vclock[t],
        post.tma_acquired[t],
        post,
        a,
        false,
    ) by {
        assert(tc_th_persist_ok(ctx, pre, g, t));
        assert(tc_bar_thread_ok(ctx, pre, g, t));
        assert(pre.tma_acquired[t].dom().contains(ctx.q_bar_addr()));
        if pre.smem_last_reads.dom().contains(a) {
            assert forall|r: nat| #[trigger] pre.smem_last_reads[a].dom().contains(r) implies r
                < ctx.n_threads() && post.vclock[t][r as int] >= pre.smem_last_reads[a][r] by {
                assert(pre.vclock[r as int][r as int] >= pre.smem_last_reads[a][r]);
            }
        }
    }
}

pub open spec fn epi_bar_ghost(ctx: TcCtaCtx, g: TcCtaGhost, pc: nat) -> TcCtaGhost {
    if pc == ctx.plan.pcs.epi_bar0_pc as nat {
        TcCtaGhost { q_phase: TcQPhase::ReusedForO, ..g }
    } else {
        TcCtaGhost { epi: TcEpiGhost { bar1_done: true, ..g.epi }, ..g }
    }
}

pub proof fn lemma_epi_block_next(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, pc: nat) -> (post:
    CtaState)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        epi_pc_is_block(ctx, pc),
        pc == ctx.plan.pcs.epi_bar0_pc as nat ==> epi_entry(ctx, pre, g),
        forall|t: int| 0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == pc,
    ensures
        cta_step_block(ctx, pre, post, pc),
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
            post,
        ),
        tc_cta_inv(ctx, post, epi_bar_ghost(ctx, g, pc)),
        tc_epi_local_inv(ctx, post, epi_bar_ghost(ctx, g, pc)),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    hide(tma_swizzle_addr);
    hide(epi_st_half_valid);
    hide(epi_tma_stores_valid);
    hide(epi_pack);
    hide(smem_halves);
    hide(epi_cell);
    hide(epi_queue_data);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(smem_byte_writable);
    hide(smem_byte_readable);
    hide(tc_th_loop_ok);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    lemma_epi_before_store(ctx, pre, g);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_epi_local_inv);
    reveal(tc_epilogue_valid);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] pre.threads[t]).pc == pc
        && pre.bar_epoch[t] == pre.bar_epoch[0] && pre.block_branch_history[t]
        == pre.block_branch_history[0] by {
        assert(tc_th_epi_ok(ctx, pre, g, t));
        assert(tc_th_epi_ok(ctx, pre, g, 0));
    }
    let post = lemma_model_bar_sync(tc_step_env(ctx), ctx.svc, ctx.c, pre, pc);
    assert(cta_step_block(ctx, pre, post, pc));
    let g2 = epi_bar_ghost(ctx, g, pc);
    lemma_epi_clock(pre, post);
    assert forall|t: int, r: int|
        0 <= t < ctx.n_threads() && 0 <= r < ctx.n_threads() implies #[trigger] post.vclock[t][r]
        >= pre.vclock[r][r] by {}
    lemma_epi_bar_memory(ctx, pre, post, g, pc);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies {
        let x = (#[trigger] pre.threads[t]).pc;
        &&& epi_regs(ctx, pre, post, t) && tc_epi_st_ok(ctx, post, g2, t)
        &&& g2.epi.fenced[t] == (post.threads[t].pc > ctx.plan.pcs.epi_fence_pc as nat)
    } by {
        assert(tc_th_persist_ok(ctx, pre, g, t) && tc_th_epi_ok(ctx, pre, g, t));
        assert(tc_epi_st_ok(ctx, pre, g, t));
        assert(post.threads[t] == spec_with_pc(pre.threads[t], pc + 1));
    }
    assert(tc_epi_store_ok(ctx, post, g2));
    assert(epi_queue(ctx, post, g2));
    assert(g2.q_phase is ReusedForO);
    assert(epi_drained(ctx, pre, g));
    lemma_epi_control(ctx, pre, post, g, g2);
    lemma_epi_smem(ctx, pre, post, g, g2);
    lemma_epi_events(ctx, pre, post, g, g2);
    reveal(tc_inv_pending);
    post
}

pub proof fn lemma_epi_bar0_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        pre.pending_loads.len() == 0,
        epi_entry(ctx, pre, g),
        cta_step_block(ctx, pre, post, ctx.plan.pcs.epi_bar0_pc as nat),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
        g2 == (TcCtaGhost { q_phase: TcQPhase::ReusedForO, ..g }),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    lemma_epi_geometry(ctx);
    let pc = ctx.plan.pcs.epi_bar0_pc as nat;
    let next = lemma_epi_block_next(ctx, pre, g, pc);
    assert(post == next);
    epi_bar_ghost(ctx, g, pc)
}

pub proof fn lemma_epi_bar1_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_epi_local_inv(ctx, pre, g),
        cta_step_block(ctx, pre, post, ctx.plan.pcs.epi_bar1_pc as nat),
    ensures
        tc_cta_inv(ctx, post, g2),
        tc_epi_local_inv(ctx, post, g2),
        g2.epi.bar1_done,
        forall|a: int|
            epi_in_q(ctx, a) ==> #[trigger] smem_byte_readable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    lemma_epi_layout(ctx);
    lemma_epi_geometry(ctx);
    let pc = ctx.plan.pcs.epi_bar1_pc as nat;
    let next = lemma_epi_block_next(ctx, pre, g, pc);
    assert(post == next);
    reveal(tc_epi_local_inv);
    let g2 = epi_bar_ghost(ctx, g, pc);
    assert(g2.q_phase is ReusedForO);
    assert forall|a: int| epi_in_q(ctx, a) implies #[trigger] smem_byte_readable(
        post.vclock[0],
        post.tma_acquired[0],
        post,
        a,
        true,
    ) by {
        assert(post.smem.dom().contains(a));
    }
    g2
}

} // verus!
