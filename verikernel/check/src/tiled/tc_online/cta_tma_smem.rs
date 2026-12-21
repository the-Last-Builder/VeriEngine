//! Shared-memory visibility across TMA load, arrival and wait steps.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Advancing clocks and appending pending loads preserves shared-memory visibility.
#[verifier::rlimit(25)]
pub(super) proof fn lemma_wait_smem_monotone(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()),
        g.th.len() == ctx.n_threads() && g2.th.len() == ctx.n_threads() && g.slots.len()
            == ctx.geo().stages as nat,
        g2.q_phase == g.q_phase && g2.slots == g.slots && g2.vt == g.vt && g2.epi == g.epi,
        forall|u: int| 0 <= u < ctx.n_threads() ==> (#[trigger] g2.th[u]).iter == g.th[u].iter,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> post.threads[u] == pre.threads[u],
        ctx.geo().backend == TcBackend::Wgmma ==> (((post.threads[t].pc
            > ctx.plan.lp.vt_bar_post_pc as nat) == (pre.threads[t].pc
            > ctx.plan.lp.vt_bar_post_pc as nat)) && ((post.threads[t].pc
            >= ctx.plan.lp.vt_start_pc as nat && post.threads[t].pc
            < ctx.plan.lp.vt_fence_pc as nat) == (pre.threads[t].pc
            >= ctx.plan.lp.vt_start_pc as nat && pre.threads[t].pc
            < ctx.plan.lp.vt_fence_pc as nat))),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && pre.pending_loads.len() <= post.pending_loads.len(),
        forall|i: int|
            0 <= i < pre.pending_loads.len() ==> post.pending_loads[i] == pre.pending_loads[i],
        forall|si: nat, ep: nat|
            #![trigger post.barrier_phase_vclock[(ctx.empty_bar_addr(si), ep)]]
            si < ctx.geo().stages ==> {
                let key = (ctx.empty_bar_addr(si), ep);
                &&& post.barrier_phase_vclock[key] == pre.barrier_phase_vclock[key]
                &&& (pre.barrier_phase_vclock.dom().contains(key)
                    ==> post.barrier_phase_vclock.dom().contains(key))
            },
        post.barriers.dom() == pre.barriers.dom(),
        forall|u: int, k: int|
            0 <= u < ctx.n_threads() && 0 <= k < ctx.n_threads() ==> (#[trigger] post.vclock[u][k])
                >= pre.vclock[u][k],
        forall|u: int, mb: int, ep: nat|
            0 <= u < ctx.n_threads() && #[trigger] tma_has_acquired(pre.tma_acquired[u], mb, ep)
                ==> tma_has_acquired(post.tma_acquired[u], mb, ep),
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(tc_q_tile_ok);
    hide(tc_slot_empty_byte_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_prologue_geo_facts(ctx);
    let geo = ctx.geo();
    assert forall|base: int, size: nat| #[trigger]
        smem_free_of_pending_loads(
            post.pending_loads,
            base,
            size,
        ) implies smem_free_of_pending_loads(pre.pending_loads, base, size) by {
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap(
            #[trigger] pre.pending_loads[i].smem_addr,
            pre.pending_loads[i].total_bytes,
            base,
            size,
        ) by {
            assert(post.pending_loads[i] == pre.pending_loads[i]);
        }
    }
    reveal(tc_inv_smem);
    reveal(spec_smem_write_observed);
    assert forall|a: int| tc_smem_fresh(pre, a) implies #[trigger] tc_smem_fresh(post, a) by {}
    assert forall|a: int| #[trigger] post.smem.dom().contains(a) implies ctx.arena_base() <= a
        < ctx.arena_base() + geo.arena_bytes by {
        assert(pre.smem.dom().contains(a));
    }
    assert forall|a: int| #[trigger] post.smem_unpublished_generic.dom().contains(a) implies {
        let o = post.smem_unpublished_generic[a] as int;
        0 <= o < ctx.n_threads() && post.smem_last_write.dom().contains(a)
            && spec_smem_write_observed(post, o, a)
    } by {
        let o = pre.smem_unpublished_generic[a] as int;
        assert(pre.smem_unpublished_generic.dom().contains(a) && spec_smem_write_observed(
            pre,
            o,
            a,
        ));
        let (w, ts) = pre.smem_last_write[a];
        assert(0 <= (w as int) < ctx.n_threads() && post.vclock[o][w as int]
            >= pre.vclock[o][w as int]);
    }
    assert forall|w: int, dh: int|
        #![trigger tc_q_tile_ok(ctx, post, w, dh)]
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && tc_q_tile_ok(
            ctx,
            pre,
            w,
            dh,
        ) implies tc_q_tile_ok(ctx, post, w, dh) by {
        reveal(tc_q_tile_ok);
        let base = ctx.q_tile_addr(w, dh);
        assert forall|a: int| base <= a < base + 8192 implies #[trigger] post.smem.dom().contains(a)
            && !post.smem_unpublished_generic.dom().contains(a)
            && !post.smem_last_write.dom().contains(a) && post.smem_tma_sync.get(a) == Some(
            (ctx.q_bar_addr(), 0nat),
        ) && (post.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
            post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                && post.vclock[r as int][r as int] >= post.smem_last_reads[a][r]) by {
            assert(pre.smem.dom().contains(a));
        }
    }
    if g2.q_phase is Filling {
        let issued = g2.q_phase->Filling_issued;
        assert forall|w: int, dh: int|
            #![trigger ctx.q_tile_addr(w, dh)]
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && w * (geo.d_halves as int)
                + dh < issued && smem_free_of_pending_loads(
                post.pending_loads,
                ctx.q_tile_addr(w, dh),
                8192,
            ) implies tc_q_tile_ok(ctx, post, w, dh) by {
            assert(tc_q_tile_ok(ctx, pre, w, dh));
        }
    }
    if g2.q_phase is ReusedForO {
        assert forall|w: int, dh: int, r: int, c: int|
            #![trigger tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c)]
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= r < 64 && 0 <= c
                < 64 implies {
            let gw = 4 * w + r / 16;
            let chunk_ord = dh * 4 + c / 16;
            let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
            if chunk_ord < g2.epi.warps_done[gw] as int {
                g2.epi.bar1_done ==> smem_byte_readable(
                    post.vclock[0],
                    post.tma_acquired[0],
                    post,
                    phys,
                    true,
                ) && smem_byte_readable(post.vclock[0], post.tma_acquired[0], post, phys + 1, true)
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
        } by {
            let gw = 4 * w + r / 16;
            let chunk_ord = dh * 4 + c / 16;
            let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
            if chunk_ord >= g2.epi.warps_done[gw] as int {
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
                    let u = 32 * gw + lane;
                    assert(smem_byte_writable(pre.vclock[u], pre.tma_acquired[u], pre, phys, false)
                        && smem_byte_writable(
                        pre.vclock[u],
                        pre.tma_acquired[u],
                        pre,
                        phys + 1,
                        false,
                    ));
                }
            }
        }
    }
    super::cta_tma_wait::lemma_wait_slot_reads(ctx, pre, post);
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
        match g2.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                let k0 = ctx.k_slot_addr(si, 0);
                assert forall|a: int|
                    k0 <= a < k0 + 2 * geo.kv_tile_bytes implies #[trigger] tc_smem_fresh(
                    post,
                    a,
                ) by {
                    assert(tc_smem_fresh(pre, a));
                }
            },
            TcSlotPhase::Empty { ep } => {
                let k0 = ctx.k_slot_addr(si, 0);
                assert forall|a: int|
                    k0 <= a < k0 + 2 * geo.kv_tile_bytes implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                ) by {
                    assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                }
            },
            TcSlotPhase::Readable { ep, iter: it, arrived: arr } => {
                assert forall|d: int| 0 <= d < geo.d_halves as int implies #[trigger] tc_kv_tile_ok(
                    ctx,
                    post,
                    si,
                    d,
                    false,
                    it,
                    ep,
                ) && tc_kv_tile_ok(ctx, post, si, d, true, it, ep) by {
                    assert(tc_kv_tile_ok(ctx, pre, si, d, false, it, ep));
                    assert(tc_kv_tile_ok(ctx, pre, si, d, true, it, ep));
                }
                assert(tc_slot_readable_reads_ok(ctx, pre, si, ep, arr));
                assert(tc_slot_readable_reads_ok(ctx, post, si, ep, arr));
            },
            TcSlotPhase::Filling { ep, iter, issued, .. } => {
                assert forall|dh: int|
                    #![trigger ctx.k_slot_addr(si, dh)]
                    0 <= dh < geo.d_halves as int implies {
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
                } by {
                    let kb = ctx.k_slot_addr(si, dh);
                    let vb = ctx.v_slot_addr(si, dh);
                    let hb = geo.kv_half_bytes as nat;
                    if smem_free_of_pending_loads(post.pending_loads, kb, hb) {
                        assert(smem_free_of_pending_loads(pre.pending_loads, kb, hb));
                    }
                    if smem_free_of_pending_loads(post.pending_loads, vb, hb) {
                        assert(smem_free_of_pending_loads(pre.pending_loads, vb, hb));
                    }
                }
            },
        }
    }
    if geo.backend == TcBackend::Wgmma {
        let spw = tc_vt_spw(geo);
        assert forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < geo.feat_dim as int && 0 <= j < 64 implies {
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let strip = d / 16;
            let gw = strip / spw;
            let step_ord = (strip % spw) * 4 + (j / 16);
            if g2.vt.ready || step_ord < g2.vt.warps_done[gw] as int {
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
            let strip = d / 16;
            let gw = strip / spw;
            let step_ord = (strip % spw) * 4 + (j / 16);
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
            } else if step_ord >= g2.vt.warps_done[gw] as int {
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
                    let u = 32 * gw + lane;
                    assert(smem_byte_writable(pre.vclock[u], pre.tma_acquired[u], pre, phys, false)
                        && smem_byte_writable(
                        pre.vclock[u],
                        pre.tma_acquired[u],
                        pre,
                        phys + 1,
                        false,
                    ));
                }
            }
        }
    }
}

} // verus!
