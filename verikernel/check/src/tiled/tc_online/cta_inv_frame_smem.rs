//! SMEM congruence / frame lemmas (`lemma_tc_smem_cong`) split out of
//! `cta_inv_frame.rs` to keep every module compact and fast.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Helper: Q-region congruence of `tc_inv_smem`.
proof fn lemma_tc_smem_q_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_smem(ctx, pre, g),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.barriers == pre.barriers && post.pending_loads
            == pre.pending_loads && post.vclock == pre.vclock && post.tma_acquired
            == pre.tma_acquired,
        g2.q_phase == g.q_phase && g2.epi == g.epi,
    ensures
        ({
            let geo = ctx.geo();
            let ab = ctx.arena_base();
            &&& (match g2.q_phase {
                TcQPhase::Uninit | TcQPhase::Init => forall|a: int|
                    ab <= a < ab + (geo.q_bytes as int) ==> #[trigger] tc_smem_fresh(post, a),
                TcQPhase::Ready => forall|w: int, dh: int|
                    0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int
                        ==> #[trigger] tc_q_tile_ok(ctx, post, w, dh),
                TcQPhase::Filling { issued, .. } => forall|w: int, dh: int|
                    #![trigger ctx.q_tile_addr(w, dh)]
                    0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int ==> {
                        let ord = w * (geo.d_halves as int) + dh;
                        let base = ctx.q_tile_addr(w, dh);
                        &&& (ord < issued as int && smem_free_of_pending_loads(
                            post.pending_loads,
                            base,
                            8192,
                        ) ==> tc_q_tile_ok(ctx, post, w, dh))
                        &&& (ord >= issued as int ==> forall|a: int|
                            base <= a < base + 8192 ==> #[trigger] tc_smem_fresh(post, a))
                    },
                TcQPhase::ReusedForO => true,
            })
            &&& (g2.q_phase is ReusedForO ==> forall|w: int, dh: int, r: int, c: int|
                #![trigger tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c)]
                0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= r < 64 && 0 <= c
                    < 64 ==> {
                    let gw = 4 * w + r / 16;
                    let chunk_ord = dh * 4 + c / 16;
                    let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
                    if chunk_ord < g2.epi.warps_done[gw] as int {
                        let row = ctx.q_cta_row0() + 64 * w + r;
                        let col = 64 * dh + c;
                        &&& smem_halves(post.smem).dom().contains(phys)
                        &&& smem_ideal_typed(Storage::Bf16, post.smem_ideal, phys) == Some(
                            tc_out_ideal(ctx, row, col),
                        )
                        &&& tc_out_bf16_ok(ctx, row, col, smem_halves(post.smem)[phys])
                        &&& (g2.epi.bar1_done ==> smem_byte_readable(
                            post.vclock[0],
                            post.tma_acquired[0],
                            post,
                            phys,
                            true,
                        ) && smem_byte_readable(
                            post.vclock[0],
                            post.tma_acquired[0],
                            post,
                            phys + 1,
                            true,
                        ))
                    } else {
                        forall|lane: int|
                            0 <= lane < 32 ==> {
                                smem_byte_writable(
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
                })
        }),
{
    reveal(tc_inv_smem);
    let geo = ctx.geo();
    let ab = ctx.arena_base();
    match g2.q_phase {
        TcQPhase::Uninit | TcQPhase::Init => {
            assert forall|a: int|
                ab <= a < ab + (geo.q_bytes as int) implies #[trigger] tc_smem_fresh(post, a) by {
                assert(tc_smem_fresh(pre, a));
            }
        },
        TcQPhase::Ready => {
            assert forall|w: int, dh: int|
                0 <= w < geo.n_wgs as int && 0 <= dh
                    < geo.d_halves as int implies #[trigger] tc_q_tile_ok(ctx, post, w, dh) by {
                assert(tc_q_tile_ok(ctx, pre, w, dh));
            }
        },
        TcQPhase::Filling { issued, .. } => {
            assert forall|w: int, dh: int|
                #![trigger ctx.q_tile_addr(w, dh)]
                0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int implies {
                let ord = w * (geo.d_halves as int) + dh;
                let base = ctx.q_tile_addr(w, dh);
                &&& (ord < issued as int && smem_free_of_pending_loads(
                    post.pending_loads,
                    base,
                    8192,
                ) ==> tc_q_tile_ok(ctx, post, w, dh))
                &&& (ord >= issued as int ==> forall|a: int|
                    base <= a < base + 8192 ==> #[trigger] tc_smem_fresh(post, a))
            } by {
                let ord = w * (geo.d_halves as int) + dh;
                let base = ctx.q_tile_addr(w, dh);
                assert(base == ctx.q_tile_addr(w, dh));
                if ord < issued as int && smem_free_of_pending_loads(
                    post.pending_loads,
                    base,
                    8192,
                ) {
                    assert(tc_q_tile_ok(ctx, pre, w, dh));
                }
                if ord >= issued as int {
                    assert forall|a: int| base <= a < base + 8192 implies #[trigger] tc_smem_fresh(
                        post,
                        a,
                    ) by {
                        assert(tc_smem_fresh(pre, a));
                    }
                }
            }
        },
        TcQPhase::ReusedForO => {
            assert forall|w: int, dh: int, r: int, c: int|
                #![trigger tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c)]
                0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= r < 64 && 0 <= c
                    < 64 implies {
                let gw = 4 * w + r / 16;
                let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
                dh * 4 + c / 16 >= g2.epi.warps_done[gw] as int ==> forall|lane: int|
                    0 <= lane < 32 ==> smem_byte_writable(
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
            } by {
                let gw = 4 * w + r / 16;
                let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
                if dh * 4 + c / 16 >= g.epi.warps_done[gw] as int {
                    assert forall|lane: int| 0 <= lane < 32 implies smem_byte_writable(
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
                    ) by {
                        assert(post.vclock[32 * gw + lane] == pre.vclock[32 * gw + lane]);
                    }
                }
            }
        },
    }
}

/// Helper: `TcSlotPhase::Filling` arm of `lemma_tc_smem_slots_cong`.
proof fn lemma_tc_smem_slot_filling_cong(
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
            == pre.smem_unpublished_generic && post.pending_loads == pre.pending_loads
            && post.barrier_phase_vclock == pre.barrier_phase_vclock,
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

/// Helper: KV ring-slot congruence of `tc_inv_smem`.
proof fn lemma_tc_smem_slots_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_smem(ctx, pre, g),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.pending_loads == pre.pending_loads
            && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.vclock == pre.vclock,
        g2.slots == g.slots,
    ensures
        forall|si: nat|
            si < ctx.geo().stages ==> match #[trigger] g2.slots[si as int] {
                TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                    let k0 = ctx.k_slot_addr(si, 0);
                    forall|a: int|
                        k0 <= a < k0 + (2 * ctx.geo().kv_tile_bytes) as int
                            ==> #[trigger] tc_smem_fresh(post, a)
                },
                TcSlotPhase::Readable { ep, iter, arrived } => {
                    &&& (forall|dh: int|
                        0 <= dh < ctx.geo().d_halves as int ==> #[trigger] tc_kv_tile_ok(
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
                        k0 <= a < k0 + (2 * ctx.geo().kv_tile_bytes) as int
                            ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a)
                },
                TcSlotPhase::Filling { ep, iter, issued, .. } => forall|dh: int|
                    #![trigger ctx.k_slot_addr(si, dh)]
                    0 <= dh < ctx.geo().d_halves as int ==> {
                        let kb = ctx.k_slot_addr(si, dh);
                        let vb = ctx.v_slot_addr(si, dh);
                        let hb = ctx.geo().kv_half_bytes as int;
                        &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                            post.pending_loads,
                            kb,
                            hb as nat,
                        ) ==> tc_kv_tile_ok(ctx, post, si, dh, false, iter, ep) && (forall|a: int|
                            kb <= a < kb + hb ==> !#[trigger] post.smem_last_reads.dom().contains(
                                a,
                            )))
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
                            vb <= a < vb + hb ==> !#[trigger] post.smem_last_reads.dom().contains(
                                a,
                            )))
                        &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                            vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(
                                ctx,
                                post,
                                si,
                                ep,
                                a,
                            ))
                    },
            },
{
    reveal(tc_inv_smem);
    let geo = ctx.geo();
    assert forall|si: nat|
        #![trigger g2.slots[si as int]]
        si < geo.stages implies match g2.slots[si as int] {
        TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_smem_fresh(post, a)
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
                k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                )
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
                    kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
                &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                    post.pending_loads,
                    vb,
                    hb as nat,
                ) ==> tc_kv_tile_ok(ctx, post, si, dh, true, iter, ep) && (forall|a: int|
                    vb <= a < vb + hb ==> !#[trigger] post.smem_last_reads.dom().contains(a)))
                &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                    vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a))
            },
    } by {
        assert(g2.slots[si as int] == g.slots[si as int]);
        match g.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                let k0 = ctx.k_slot_addr(si, 0);
                assert forall|a: int|
                    k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int implies #[trigger] tc_smem_fresh(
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
                lemma_tc_smem_slot_filling_cong(ctx, pre, post, si, ep, iter);
            },
        }
    }
}

/// Frame lemma for `tc_inv_smem` when SMEM, clocks, pending loads, and `(q_phase, slots, vt, epi)` are unchanged.
pub proof fn lemma_tc_smem_cong(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        tc_inv_smem(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads(),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers,
        post.pending_loads == pre.pending_loads && post.barrier_phase_vclock
            == pre.barrier_phase_vclock,
        post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired,
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi,
        ctx.geo().backend == TcBackend::Wgmma ==> forall|u: int|
            0 <= u < ctx.n_threads() ==> {
                &&& ((#[trigger] post.threads[u]).pc > ctx.plan.lp.vt_bar_post_pc as nat
                    && g2.th[u].iter == g2.vt.iter ==> pre.threads[u].pc
                    > ctx.plan.lp.vt_bar_post_pc as nat && g.th[u].iter == g.vt.iter)
                &&& (post.threads[u].pc >= ctx.plan.lp.vt_start_pc as nat && post.threads[u].pc
                    < ctx.plan.lp.vt_fence_pc as nat && g2.th[u].iter == g2.vt.iter
                    ==> pre.threads[u].pc >= ctx.plan.lp.vt_start_pc as nat && pre.threads[u].pc
                    < ctx.plan.lp.vt_fence_pc as nat && g.th[u].iter == g.vt.iter)
            },
        ctx.geo().backend == TcBackend::Wgmma ==> {
            &&& ctx.n_threads() == 128 * (ctx.geo().n_wgs as nat)
            &&& (ctx.geo().n_wgs == 1 || ctx.geo().n_wgs == 2)
            &&& (ctx.geo().feat_dim == 64 || ctx.geo().feat_dim == 128)
        },
    ensures
        tc_inv_smem(ctx, post, g2),
{
    lemma_tc_smem_q_cong(ctx, pre, post, g, g2);
    lemma_tc_smem_slots_cong(ctx, pre, post, g, g2);
    reveal(tc_inv_smem);
    reveal(spec_smem_write_observed);
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        0 <= o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
            && spec_smem_write_observed(post, o, a)
    } by {
        assert(pre.smem_unpublished_generic.dom().contains(a));
    }
    let geo = ctx.geo();
    if geo.backend == TcBackend::Wgmma {
        let spw = tc_vt_spw(geo);
        assert forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies {
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let gw = (d / 16) / spw;
            if g2.vt.ready || ((d / 16) % spw) * 4 + (j / 16) < g2.vt.warps_done[gw] as int {
                g2.vt.ready ==> forall|u: int|
                    0 <= u < ctx.n_threads() && #[trigger] post.threads[u].pc
                        > ctx.plan.lp.vt_bar_post_pc as nat && g2.th[u].iter == g2.vt.iter
                        ==> smem_byte_readable(
                        post.vclock[u],
                        post.tma_acquired[u],
                        post,
                        phys,
                        true,
                    ) && smem_byte_readable(
                        post.vclock[u],
                        post.tma_acquired[u],
                        post,
                        phys + 1,
                        true,
                    )
            } else {
                forall|lane: int|
                    0 <= lane < 32 ==> {
                        (post.threads[32 * gw + lane].pc >= ctx.plan.lp.vt_start_pc as nat
                            && post.threads[32 * gw + lane].pc < ctx.plan.lp.vt_fence_pc as nat
                            && g2.th[32 * gw + lane].iter == g2.vt.iter) ==> smem_byte_writable(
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
        } by {
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let gw = (d / 16) / spw;
            if g2.vt.ready || ((d / 16) % spw) * 4 + (j / 16) < g2.vt.warps_done[gw] as int {
                if g2.vt.ready {
                    assert forall|u: int|
                        0 <= u < ctx.n_threads() && #[trigger] post.threads[u].pc
                            > ctx.plan.lp.vt_bar_post_pc as nat && g2.th[u].iter
                            == g2.vt.iter implies smem_byte_readable(
                        post.vclock[u],
                        post.tma_acquired[u],
                        post,
                        phys,
                        true,
                    ) && smem_byte_readable(
                        post.vclock[u],
                        post.tma_acquired[u],
                        post,
                        phys + 1,
                        true,
                    ) by {
                        assert(pre.threads[u].pc > ctx.plan.lp.vt_bar_post_pc as nat && g.th[u].iter
                            == g.vt.iter);
                    }
                }
            } else {
                assert forall|lane: int|
                    0 <= lane < 32 && post.threads[32 * gw + lane].pc
                        >= ctx.plan.lp.vt_start_pc as nat && post.threads[32 * gw + lane].pc
                        < ctx.plan.lp.vt_fence_pc as nat && g2.th[32 * gw + lane].iter
                        == g2.vt.iter implies smem_byte_writable(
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
                ) by {
                    assert(pre.threads[32 * gw + lane].pc >= ctx.plan.lp.vt_start_pc as nat
                        && pre.threads[32 * gw + lane].pc < ctx.plan.lp.vt_fence_pc as nat
                        && g.th[32 * gw + lane].iter == g.vt.iter);
                }
            }
        }
    }
}

} // verus!
