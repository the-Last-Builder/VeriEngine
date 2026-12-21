//! A service step changes neither instructions nor active scratch registers.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
use super::cta_ring_frame::*;
use super::cta_ring_inv::*;
use super::cta_ring_tma::*;
use super::cta_ring_tma_layout::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_service_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    idx: int,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        tc_ring_local_inv(ctx, pre, g),
        tc_prologue_scratch_inv(ctx, pre, g),
        0 <= idx < pre.pending_loads.len(),
        g2 == g || g2 == tc_tma_done_ghost(ctx, pre, g, idx),
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        post.threads == pre.threads,
        post.ideal_regs == pre.ideal_regs,
        post.packed_regs == pre.packed_regs,
        post.global_ideal == pre.global_ideal,
        post.tma_acquired == pre.tma_acquired,
        post.vclock == pre.vclock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.barriers == pre.barriers.insert(
            pre.pending_loads[idx].mbar_addr,
            post.barriers[pre.pending_loads[idx].mbar_addr],
        ),
        post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
            == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock,
    ensures
        g2.th == g.th && g2.vt == g.vt && g2.epi == g.epi && g2.row_scores == g.row_scores,
        g2.q_phase == g.q_phase || g2.q_phase is Ready,
        forall|s: nat|
            s < ctx.geo().stages ==> tc_slot_frame(
                #[trigger] g.slots[s as int],
                g2.slots[s as int],
                false,
            ),
        tc_inv_threads(ctx, post, g2),
        tc_ring_local_inv(ctx, post, g2),
        tc_prologue_scratch_inv(ctx, post, g2),
{
    hide(tc_pending_load_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_load_layout(ctx, pre, g, idx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let mb = pre.pending_loads[idx].mbar_addr;
    let geo = ctx.geo();
    if mb != ctx.q_bar_addr() {
        let si = choose|s: nat| s < geo.stages && mb == ctx.full_bar_addr(s);
        assert(si < geo.stages && mb == ctx.full_bar_addr(si));
    }
    assert forall|s: nat| s < geo.stages implies {
        let a = #[trigger] g.slots[s as int];
        let b = g2.slots[s as int];
        &&& tc_slot_frame(a, b, false)
        &&& (a != b ==> a is Filling && a->Filling_expect_done && b is Readable && b->Readable_iter
            == a->Filling_iter && a->Filling_ep == b->Readable_ep)
        &&& mb != ctx.empty_bar_addr(s)
    } by {}
    if pre.threads[0].pc == ctx.pm.init_if_pc + 1 {
        assert(tc_th_prologue_ok(ctx, pre, g, 0));
    }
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
        lemma_tc_th_unchanged_ok(ctx, pre, post, g, g2, u);
    }
    assert(tc_prologue_scratch_inv(ctx, post, g2)) by {
        reveal(tc_prologue_scratch_inv);
    }
    assert(!(g.q_phase is ReusedForO)) by {
        reveal(tc_inv_pending);
    }
    assert forall|s: nat| s < geo.stages implies #[trigger] tc_empty_frame(
        ctx,
        pre,
        post,
        g,
        s,
    ) by {
        assert(mb != ctx.empty_bar_addr(s));
        assert(tc_slot_frame(g.slots[s as int], g2.slots[s as int], false));
    }
    lemma_ring_local_frame(ctx, pre, post, g, g2);
}

} // verus!
