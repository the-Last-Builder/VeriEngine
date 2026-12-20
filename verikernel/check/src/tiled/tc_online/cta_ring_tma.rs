//! `cta_step_tma_service` preservation proofs (partial-chunk and tile-completion
//! transitions `Q: Filling -> Ready` and `KV slot: Filling -> Readable`).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_prologue_inv::*;
use super::cta_ring_frame::*;
use super::cta_ring_inv::*;
use super::cta_ring_tma_bar::*;
use super::cta_ring_tma_frame::*;
use super::cta_ring_tma_geom::*;
use super::cta_ring_tma_layout::*;
use super::cta_ring_tma_partial::*;
use super::cta_ring_tma_pending::*;
use super::cta_ring_tma_smem::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_kv::*;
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

/// Compute the next ghost state after completing pending TMA load `idx` (when `rem == 0`).
pub open spec fn tc_tma_done_ghost(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    idx: int,
) -> TcCtaGhost {
    let ld = pre.pending_loads[idx];
    let mb = ld.mbar_addr;
    let rem_after = tc_pending_rem(pre.pending_loads.remove(idx), mb);
    if mb == ctx.q_bar_addr() {
        match g.q_phase {
            TcQPhase::Filling { expect_done: true, .. } if rem_after == 0 => TcCtaGhost {
                q_phase: TcQPhase::Ready,
                ..g
            },
            _ => g,
        }
    } else {
        let si = choose|si: nat| si < ctx.geo().stages && mb == ctx.full_bar_addr(si);
        match g.slots[si as int] {
            TcSlotPhase::Filling { ep, iter, expect_done: true, .. } if rem_after
                == 0 => TcCtaGhost {
                slots: g.slots.update(
                    si as int,
                    TcSlotPhase::Readable {
                        ep,
                        iter,
                        arrived: Seq::new(ctx.n_threads(), |_: int| false),
                    },
                ),
                ..g
            },
            _ => g,
        }
    }
}

/// Partial-chunk `cta_step_tma_service` preservation (`chunk < ld.remaining_bytes`, `g2 == g`).
#[verifier::rlimit(20)]
proof fn lemma_tma_service_partial(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    idx: int,
    chunk: u32,
)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        0 <= idx < pre.pending_loads.len(),
        0 < chunk < pre.pending_loads[idx].remaining_bytes,
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            idx,
            chunk,
            Seq::empty(),
        ),
    ensures
        tc_inv_shapes(ctx, post, g),
        tc_inv_barriers(ctx, post, g),
        tc_inv_smem(ctx, post, g),
        tc_inv_pending(ctx, post, g),
        tc_inv_events(ctx, post, g),
{
    hide(tc_c_slot);
    hide(tc_unarrived_count);
    hide(tma_has_acquired);

    hide(tc_bar_thread_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_load_layout(ctx, pre, g, idx);
    reveal(tc_inv_shapes);
    lemma_exec_tma_service_raw(tc_step_env(ctx), pre, post, idx, chunk, Seq::empty());
    let ld = pre.pending_loads[idx];
    let mb = ld.mbar_addr;
    let rem = (ld.remaining_bytes - chunk as nat) as nat;
    lemma_pending_rem_update(pre.pending_loads, idx, rem, mb);
    lemma_pending_rem_pos_of_elem(post.pending_loads, idx, mb);
    assert(tc_pending_rem(post.pending_loads, mb) > 0);
    assert(post.barriers[mb].generation == pre.barriers[mb].generation && post.barriers[mb].observed
        == pre.barriers[mb].observed) by {
        reveal(tc_inv_barriers);
        if mb != ctx.q_bar_addr() {
            let si = choose|si: nat| si < ctx.geo().stages && mb == ctx.full_bar_addr(si);
            assert(tc_bar_slot_ok(ctx, pre, g, si));
        }
    }
    assert(tc_inv_shapes(ctx, post, g)) by {
        reveal(tc_inv_shapes);
    }
    assert(tc_inv_barriers(ctx, post, g)) by {
        reveal(tc_inv_barriers);
        assert forall|si: nat|
            #![trigger ctx.full_bar_addr(si)]
            si < ctx.geo().stages implies tc_pending_rem(post.pending_loads, ctx.full_bar_addr(si))
            == (if ctx.full_bar_addr(si) == mb {
            tc_pending_rem(pre.pending_loads, mb) - chunk as nat
        } else {
            tc_pending_rem(pre.pending_loads, ctx.full_bar_addr(si)) as int
        }) by {
            lemma_pending_rem_update(pre.pending_loads, idx, rem, ctx.full_bar_addr(si));
        }
        lemma_pending_rem_update(pre.pending_loads, idx, rem, ctx.q_bar_addr());
        assert forall|si: nat|
            #![trigger ctx.full_bar_addr(si)]
            #![trigger g.slots[si as int]]
            #![trigger tc_bar_slot_ok(ctx, post, g, si)]
            si < ctx.geo().stages implies tc_bar_slot_ok(ctx, post, g, si) by {
            assert(tc_bar_slot_ok(ctx, pre, g, si) && ctx.empty_bar_addr(si) != mb);
        }
        assert forall|u: int|
            #![trigger g.th[u]]
            #![trigger post.threads[u]]
            #![trigger tc_bar_thread_ok(ctx, post, g, u)]
            0 <= u < ctx.n_threads() implies tc_bar_thread_ok(ctx, post, g, u) by {
            assert(tc_bar_thread_ok(ctx, pre, g, u));
            reveal(tc_bar_thread_ok);
            assert(post.barriers[mb].generation == pre.barriers[mb].generation
                && post.barriers[mb].observed == pre.barriers[mb].observed);
        }
    }
    lemma_partial_smem(ctx, pre, post, g, idx, chunk);
    lemma_partial_pending(ctx, pre, post, g, idx, chunk);
    lemma_tc_events_cong(ctx, pre, post, g, g);
}

/// Top-level `cta_step_tma_service` preservation proof (partial or complete, Q or KV).
pub proof fn lemma_tma_service_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    svc: (int, u32),
    reads: Seq<MemoryEvent>,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g) && tc_prologue_scratch_inv(ctx, pre, g),
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            svc.0,
            svc.1,
            reads,
        ),
        tc_ring_local_inv(ctx, pre, g),
    ensures
        g2.th == g.th && g2.vt == g.vt && g2.epi == g.epi && g2.row_scores == g.row_scores,
        g2.q_phase == g.q_phase || g2.q_phase is Ready,
        forall|s: nat|
            s < ctx.geo().stages ==> tc_slot_frame(
                #[trigger] g.slots[s as int],
                g2.slots[s as int],
                false,
            ),
        tc_cta_inv(ctx, post, g2) && tc_prologue_scratch_inv(ctx, post, g2) && tc_ring_local_inv(
            ctx,
            post,
            g2,
        ),
{
    hide(tc_pending_load_ok);
    let (idx, chunk) = svc;
    lemma_prologue_geo_facts(ctx);
    lemma_exec_tma_service_raw(tc_step_env(ctx), pre, post, idx, chunk, reads);
    let ld = pre.pending_loads[idx];
    lemma_load_layout(ctx, pre, g, idx);
    lemma_ring_filling_laps(ctx, pre, g);
    if (chunk as nat) < ld.remaining_bytes {
        assert(reads =~= Seq::<MemoryEvent>::empty());
        lemma_tma_service_partial(ctx, pre, post, g, idx, chunk);
        lemma_service_frame(ctx, pre, post, g, g, idx);
        g
    } else {
        lemma_pending_load_clean_mem(ctx, pre, g);
        let g2 = tc_tma_done_ghost(ctx, pre, g, idx);
        assert(tc_inv_shapes(ctx, post, g2)) by {
            reveal(tc_inv_shapes);
        }
        lemma_tma_done_barriers(ctx, pre, post, g, g2, idx);
        lemma_done_events(ctx, pre, post, g, idx, reads);
        lemma_tma_done_smem(ctx, pre, post, (g, g2), idx, reads);
        lemma_service_frame(ctx, pre, post, g, g2, idx);
        g2
    }
}

} // verus!
