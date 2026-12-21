//! Shared bytes and complete tiles outside the destination of a serviced load.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::cta_ring_tma_geom::*;
use super::cta_tma_kv::*;
use super::cta_tma_tiles::*;
use super::plan_extract::*;
use super::plan_types::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_unchanged_byte(pre: CtaState, post: CtaState, a: int) -> bool {
    &&& post.smem.get(a) == pre.smem.get(a)
    &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
    &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
    &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
    &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
    &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
}

pub open spec fn tc_load_bytes_frame(pre: CtaState, post: CtaState, ld: PendingTmaLoad) -> bool {
    &&& post.vclock == pre.vclock && post.threads == pre.threads && post.tma_acquired
        == pre.tma_acquired
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barriers.dom()
        == pre.barriers.dom()
    &&& forall|a: int|
        #![trigger tc_unchanged_byte(pre,post,a)]
        #![trigger post.smem.dom().contains(a)]
        #![trigger post.smem_unpublished_generic.dom().contains(a)]
        #![trigger post.smem_last_reads.dom().contains(a)]
        #![trigger post.smem_tma_sync.get(a)]
        #![trigger post.smem_last_write.dom().contains(a)]
        !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> tc_unchanged_byte(pre, post, a)
}

pub(super) proof fn lemma_copy_tiles(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    ld: PendingTmaLoad,
)
    requires
        ctx.wf(),
        tc_load_bytes_frame(pre, post, ld),
    ensures
        ({
            let geo = ctx.geo();
            &&& (forall|w: int, dh: int|
                0 <= w < geo.n_wgs && 0 <= dh < geo.d_halves && tc_q_tile_ok(ctx, pre, w, dh)
                    && !spans_overlap(ctx.q_tile_addr(w, dh), 8192, ld.smem_addr, ld.total_bytes)
                    ==> #[trigger] tc_q_tile_ok(ctx, post, w, dh))
            &&& (forall|si: nat, dh: int, is_v: bool, iter: nat, ep: nat|
                si < geo.stages && 0 <= dh < geo.d_halves && tc_kv_tile_ok(
                    ctx,
                    pre,
                    si,
                    dh,
                    is_v,
                    iter,
                    ep,
                ) && !spans_overlap(
                    tc_kv_tile_base(ctx, si, dh, is_v),
                    geo.kv_half_bytes as nat,
                    ld.smem_addr,
                    ld.total_bytes,
                ) ==> #[trigger] tc_kv_tile_ok(ctx, post, si, dh, is_v, iter, ep))
        }),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tma_swizzle_addr);
    lemma_prologue_geo_facts(ctx);
    lemma_cta_regions_valid(ctx);
    let geo = ctx.geo();
    let lo = ld.smem_addr;
    assert forall|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && tc_q_tile_ok(ctx, pre, w, dh)
            && !spans_overlap(
            ctx.q_tile_addr(w, dh),
            8192nat,
            lo,
            ld.total_bytes,
        ) implies #[trigger] tc_q_tile_ok(ctx, post, w, dh) by {
        if tc_q_tile_ok(ctx, pre, w, dh) && !spans_overlap(
            ctx.q_tile_addr(w, dh),
            8192nat,
            lo,
            ld.total_bytes,
        ) {
            reveal(tc_q_tile_ok);
            let base = ctx.q_tile_addr(w, dh);
            lemma_q_tile_geom(ctx, w, dh);
            assert forall|r: int, c: int|
                #![trigger tc_swz_half_addr(base, r, c)]
                0 <= r < 64 && 0 <= c < 64 implies {
                let phys = tc_swz_half_addr(base, r, c);
                smem_halves(post.smem).dom().contains(phys) && smem_halves(post.smem)[phys]
                    == smem_halves(pre.smem)[phys] && smem_ideal_typed(
                    Storage::Bf16,
                    post.smem_ideal,
                    phys,
                ) == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys)
            } by {
                lemma_tma_4d_elem_geom(
                    64,
                    (64 * dh, ctx.q_cta_row0() + 64 * w, ctx.cta_head(), ctx.cta_batch()),
                    base,
                    (r, c),
                );
                let a = tc_swz_half_addr(base, r, c);
                assert(tc_unchanged_byte(pre, post, a) && tc_unchanged_byte(pre, post, a + 1));
            }
        }
    }
    assert forall|si: nat, dh: int, is_v: bool, iter: nat, ep: nat|
        si < geo.stages && 0 <= dh < geo.d_halves as int && tc_kv_tile_ok(
            ctx,
            pre,
            si,
            dh,
            is_v,
            iter,
            ep,
        ) && !spans_overlap(
            tc_kv_tile_base(ctx, si, dh, is_v),
            geo.kv_half_bytes as nat,
            lo,
            ld.total_bytes,
        ) implies #[trigger] tc_kv_tile_ok(ctx, post, si, dh, is_v, iter, ep) by {
        reveal(tc_kv_tile_ok);
        lemma_kv_slot_geom(ctx, TcKvIssue { si, ep, iter, dh, is_v });
        let base = tc_kv_tile_base(ctx, si, dh, is_v);
        assert forall|r: int, c: int|
            #![trigger tc_swz_half_addr(base, r, c)]
            0 <= r < geo.bc as int && 0 <= c < 64 implies {
            let phys = tc_swz_half_addr(base, r, c);
            smem_halves(post.smem).dom().contains(phys) && smem_halves(post.smem)[phys]
                == smem_halves(pre.smem)[phys] && smem_ideal_typed(
                Storage::Bf16,
                post.smem_ideal,
                phys,
            ) == smem_ideal_typed(Storage::Bf16, pre.smem_ideal, phys)
        } by {
            lemma_tma_4d_elem_geom(
                geo.bc,
                (64 * dh, (iter as int) * (geo.bc as int), ctx.kv_head(), ctx.cta_batch()),
                base,
                (r, c),
            );
            let a = tc_swz_half_addr(base, r, c);
            assert(tc_unchanged_byte(pre, post, a) && tc_unchanged_byte(pre, post, a + 1));
        }
    }
}

pub(super) proof fn lemma_copy_vt(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    ld: PendingTmaLoad,
)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, pre, g),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_load_bytes_frame(pre, post, ld),
        ld.smem_addr + ld.total_bytes <= ctx.vt_base(),
    ensures
        ({
            let geo = ctx.geo();
            let n = ctx.n_threads();
            let spw: int = tc_vt_spw(geo);
            forall|d: int, j: int|
                #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
                0 <= d < geo.feat_dim as int && 0 <= j < 64 ==> {
                    let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
                    let strip = d / 16;
                    let gw = strip / spw;
                    let step_ord = (strip % spw) * 4 + (j / 16);
                    if g.vt.ready || step_ord < g.vt.warps_done[gw] as int {
                        let h = ctx.v_half((g.vt.iter as int) * 64 + j, d);
                        &&& smem_halves(post.smem).dom().contains(phys)
                        &&& smem_halves(post.smem)[phys] == h
                        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                            Cut::point(Storage::Bf16.decode(h as int)),
                        )
                        &&& (g.vt.ready ==> forall|t: int|
                            0 <= t < n && #[trigger] post.threads[t].pc
                                > ctx.plan.lp.vt_bar_post_pc as nat && g.th[t].iter == g.vt.iter
                                ==> smem_byte_readable(
                                post.vclock[t],
                                post.tma_acquired[t],
                                post,
                                phys,
                                true,
                            ) && smem_byte_readable(
                                post.vclock[t],
                                post.tma_acquired[t],
                                post,
                                phys + 1,
                                true,
                            ))
                    } else {
                        forall|lane: int|
                            0 <= lane < 32 ==> {
                                (post.threads[32 * gw + lane].pc >= ctx.plan.lp.vt_start_pc as nat
                                    && post.threads[32 * gw + lane].pc
                                    < ctx.plan.lp.vt_fence_pc as nat && g.th[32 * gw + lane].iter
                                    == g.vt.iter) ==> smem_byte_writable(
                                    #[trigger] post.vclock[32 * gw + lane],
                                    post.tma_acquired[32 * gw + lane],
                                    post,
                                    phys,
                                    false,
                                ) && smem_byte_writable(
                                    post.vclock[32 * gw + lane],
                                    post.tma_acquired[32 * gw + lane],
                                    post,
                                    phys + 1,
                                    false,
                                )
                            }
                    }
                }
        }),
{
    hide(tma_swizzle_addr);
    lemma_cta_regions_valid(ctx);
    assert(ctx.vt_base() % 1024 == 0 && ctx.vt_base() >= 0) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    reveal(tc_inv_smem);
    assert forall|d: int, j: int|
        #![trigger tc_swz_half_addr(ctx.vt_base(),d,j)]
        0 <= d < ctx.geo().feat_dim && 0 <= j < 64 implies {
        let a = tc_swz_half_addr(ctx.vt_base(), d, j);
        tc_unchanged_byte(pre, post, a) && tc_unchanged_byte(pre, post, a + 1)
    } by {
        let lin = ctx.vt_base() + 128 * d + 2 * j;
        lemma_xor128_same_row(lin);
        assert(tc_swz_half_addr(ctx.vt_base(), d, j) >= ctx.vt_base());
    }
}

} // verus!
