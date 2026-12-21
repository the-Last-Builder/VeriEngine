//! A partial service changes the byte count without changing the loaded spans.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_inv::*;
use super::cta_ring_tma_copy::*;
use super::cta_ring_tma_geom::*;
use super::cta_ring_tma_layout::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_kv::*;
use super::plan_types::*;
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

proof fn lemma_partial_slot(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    si: nat,
    ep: nat,
    iter: nat,
)
    requires
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.barrier_phase_vclock
            == pre.barrier_phase_vclock,
    ensures
        forall|dh: int|
            #![trigger ctx.k_slot_addr(si, dh)]
            0 <= dh < ctx.geo().d_halves as int ==> {
                let kb = ctx.k_slot_addr(si, dh);
                let vb = ctx.v_slot_addr(si, dh);
                let hb = ctx.geo().kv_half_bytes as int;
                &&& (tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep) ==> tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    false,
                    iter,
                    ep,
                ))
                &&& (tc_kv_tile_ok(ctx, pre, si, dh, true, iter, ep) ==> tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    dh,
                    true,
                    iter,
                    ep,
                ))
                &&& (forall|a: int|
                    kb <= a < kb + hb && tc_slot_empty_byte_ok(ctx, pre, si, ep, a)
                        ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
                &&& (forall|a: int|
                    vb <= a < vb + hb && tc_slot_empty_byte_ok(ctx, pre, si, ep, a)
                        ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
            },
{
}

#[verifier::rlimit(20)]
pub(super) proof fn lemma_partial_smem(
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
        tc_inv_smem(ctx, post, g),
{
    hide(tc_pending_load_ok);
    hide(tc_q_tile_ok);
    lemma_load_layout(ctx, pre, g, idx);
    lemma_exec_tma_service_raw(tc_step_env(ctx), pre, post, idx, chunk, Seq::empty());
    let ld = pre.pending_loads[idx];
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert(g.slots.len() == ctx.geo().stages) by {
        reveal(tc_inv_shapes);
    }
    assert forall|w: int, d: int| tc_q_tile_ok(ctx, pre, w, d) implies #[trigger] tc_q_tile_ok(
        ctx,
        post,
        w,
        d,
    ) by {
        reveal(tc_q_tile_ok);
    }
    assert(tc_inv_smem(ctx, post, g)) by {
        reveal(tc_inv_smem);
        reveal(spec_smem_write_observed);
        lemma_pending_load_clean_mem(ctx, pre, g);
        if ctx.geo().backend == TcBackend::Wgmma {
            assert(tc_load_bytes_frame(pre, post, ld));
            lemma_copy_vt(ctx, pre, post, g, ld);
        }
        assert forall|a: int, len: nat| #[trigger]
            smem_free_of_pending_loads(
                post.pending_loads,
                a,
                len,
            ) implies smem_free_of_pending_loads(pre.pending_loads, a, len) by {
            assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap(
                #[trigger] pre.pending_loads[i].smem_addr,
                pre.pending_loads[i].total_bytes,
                a,
                len,
            ) by {
                assert(!spans_overlap(
                    post.pending_loads[i].smem_addr,
                    post.pending_loads[i].total_bytes,
                    a,
                    len,
                ));
            }
        }
        let geo = ctx.geo();
        assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
            let o = post.smem_unpublished_generic[a] as int;
            0 <= o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
                && spec_smem_write_observed(post, o, a)
        } by {
            assert(pre.smem_unpublished_generic.dom().contains(a));
        }
        assert forall|a: int| tc_smem_fresh(pre, a) implies #[trigger] tc_smem_fresh(post, a) by {}
        assert forall|si: nat|
            #![trigger g.slots[si as int]]
            si < geo.stages implies match g.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                let k0 = ctx.k_slot_addr(si, 0);
                forall|a: int|
                    k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_smem_fresh(
                        post,
                        a,
                    )
            },
            TcSlotPhase::Readable { ep, iter, arrived } => {
                &&& (forall|dh: int|
                    0 <= dh < geo.d_halves as int ==> #[trigger] tc_kv_tile_ok(
                        ctx,
                        post,
                        si,
                        dh,
                        false,
                        iter,
                        ep,
                    ) && tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep))
                &&& tc_slot_readable_reads_ok(ctx, post, si, ep, arrived)
            },
            TcSlotPhase::Empty { ep } => {
                let k0 = ctx.k_slot_addr(si, 0);
                forall|a: int|
                    k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int
                        ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a)
            },
            TcSlotPhase::Filling { ep, iter, issued, .. } => forall|dh: int|
                #![trigger ctx.k_slot_addr(si, dh)]
                0 <= dh < geo.d_halves as int ==> {
                    let kb = ctx.k_slot_addr(si, dh);
                    let vb = ctx.v_slot_addr(si, dh);
                    let hb = geo.kv_half_bytes as int;
                    &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                        post.pending_loads,
                        kb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep) && (forall|a: int|
                        kb <= a < kb + hb ==> !#[trigger] post.smem_last_reads.dom().contains(a)))
                    &&& (2 * dh >= issued as int ==> forall|a: int|
                        kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            si,
                            ep,
                            a,
                        ))
                    &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                        post.pending_loads,
                        vb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep) && (forall|a: int|
                        vb <= a < vb + hb ==> !#[trigger] post.smem_last_reads.dom().contains(a)))
                    &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                        vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                            ctx,
                            post,
                            si,
                            ep,
                            a,
                        ))
                },
        } by {
            match g.slots[si as int] {
                TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                    let k0 = ctx.k_slot_addr(si, 0);
                    assert forall|a: int|
                        k0 <= a < k0 + (2
                            * geo.kv_tile_bytes) as int implies #[trigger] tc_smem_fresh(
                        post,
                        a,
                    ) by {
                        assert(tc_smem_fresh(pre, a));
                    }
                },
                TcSlotPhase::Readable { ep, iter, arrived } => {
                    assert forall|dh: int|
                        0 <= dh < geo.d_halves as int implies #[trigger] tc_kv_tile_ok(
                        ctx,
                        post,
                        si,
                        dh,
                        false,
                        iter,
                        ep,
                    ) && tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep) by {
                        assert(tc_kv_tile_ok(ctx, pre, si, dh, false, iter, ep));
                        assert(tc_kv_tile_ok(ctx, pre, si, dh, true, iter, ep));
                    }
                    assert(tc_slot_readable_reads_ok(ctx, pre, si, ep, arrived));
                },
                TcSlotPhase::Empty { ep } => {
                    let k0 = ctx.k_slot_addr(si, 0);
                    assert forall|a: int|
                        k0 <= a < k0 + (2
                            * geo.kv_tile_bytes) as int implies #[trigger] tc_slot_empty_byte_ok(
                        ctx,
                        post,
                        si,
                        ep,
                        a,
                    ) by {
                        assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                    }
                },
                TcSlotPhase::Filling { ep, iter, issued, .. } => {
                    lemma_partial_slot(ctx, pre, post, si, ep, iter);
                },
            }
        }
    }
}

pub(super) proof fn lemma_partial_pending(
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
        tc_inv_pending(ctx, post, g),
{
    hide(tc_pending_load_ok);
    lemma_exec_tma_service_raw(tc_step_env(ctx), pre, post, idx, chunk, Seq::empty());
    assert(tc_inv_pending(ctx, post, g)) by {
        reveal(tc_inv_pending);
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g,
            #[trigger] post.pending_loads[i],
        ) by {
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
            if i == idx {
                reveal(tc_pending_load_ok);
            }
        }
        assert forall|i: int, j: int| 0 <= i < j < post.pending_loads.len() implies !spans_overlap(
            #[trigger] post.pending_loads[i].smem_addr,
            post.pending_loads[i].total_bytes,
            #[trigger] post.pending_loads[j].smem_addr,
            post.pending_loads[j].total_bytes,
        ) by {
            assert(!spans_overlap(
                pre.pending_loads[i].smem_addr,
                pre.pending_loads[i].total_bytes,
                pre.pending_loads[j].smem_addr,
                pre.pending_loads[j].total_bytes,
            ));
        }
    }
}

} // verus!
