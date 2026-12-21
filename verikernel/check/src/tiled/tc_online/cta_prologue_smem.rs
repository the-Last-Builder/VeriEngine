//! Shared memory, pending operations and events during barrier initialization.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_aux::*;
use super::plan_extract::*;
use super::plan_types::*;
use verikernel_model::launch::SwizzleKind;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Swizzled Hopper `V_T` half-word `(d, j)` lies inside the SMEM arena.
proof fn lemma_vt_half_in_arena(ctx: TcCtaCtx, d: int, j: int)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::Wgmma,
        0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64,
    ensures
        ctx.arena_base() <= tc_swz_half_addr(ctx.vt_base(), d, j),
        tc_swz_half_addr(ctx.vt_base(), d, j) + 2 <= ctx.arena_base() + (
        ctx.geo().arena_bytes as int),
{
    assert(ctx.geo().vt_off + ctx.geo().feat_dim * 128 <= ctx.geo().arena_bytes && ctx.geo().vt_off
        % 1024 == 0 && ctx.arena_base() % 1024 == 0 && ctx.arena_base() >= 0) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        lemma_cta_regions_valid(ctx);
    }
    let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
    let lin = ctx.vt_base() + 128 * d + 2 * j;
    let chunk = lin / 16;
    let row = lin / 128;
    let off = lin % 16;
    reveal_with_fuel(xor_bits, 4);
    let xb = xor_bits(chunk % 8, row % 8, 3);
    vstd::arithmetic::div_mod::lemma_div_denominator(lin, 16, 8);
    assert(0 <= xb < 8 && phys == (row * 8 + xb) * 16 + off && off % 2 == 0);
    assert(ctx.arena_base() <= phys && phys + 2 <= ctx.arena_base() + (
    ctx.geo().arena_bytes as int)) by (nonlinear_arith)
        requires
            ctx.arena_base() >= 0,
            ctx.arena_base() % 1024 == 0,
            ctx.geo().vt_off % 1024 == 0,
            0 <= d < ctx.geo().feat_dim as int,
            0 <= j < 64,
            ctx.geo().vt_off + ctx.geo().feat_dim * 128 <= ctx.geo().arena_bytes,
            lin == ctx.vt_base() + 128 * d + 2 * j,
            row == lin / 128,
            0 <= off < 16,
            off % 2 == 0,
            0 <= xb < 8,
            phys == (row * 8 + xb) * 16 + off,
    ;
}

/// Isolated `tc_inv_smem` preservation for leader init steps `init_if_pc + 1 .. bar0_pc - 1`.
proof fn lemma_init_leader_smem(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())
            && ctx.n_threads() > 0,
        ctx.pm.init_if_pc as nat + 1 <= pre.threads[0].pc < (ctx.pm.bar0_pc - 1) as nat,
        post.threads[0].pc == pre.threads[0].pc + 1,
        forall|u: int|
            1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u] && post.vclock[u]
                == pre.vclock[u],
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] post.vclock[u]).len() == ctx.n_threads() && (
            forall|k: int| 0 <= k < ctx.n_threads() ==> post.vclock[u][k] >= pre.vclock[u][k]),
        post.tma_acquired == pre.tma_acquired,
        forall|mb: int| #[trigger]
            post.barriers.dom().contains(mb) ==> !spans_overlap(
                ctx.arena_base(),
                ctx.geo().arena_bytes as nat,
                mb,
                8,
            ),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        g2.vt == g.vt && !g.vt.ready && g2.epi == g.epi && g2.row_scores == g.row_scores && g2.th
            == g.th,
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        (g.q_phase is Uninit || g.q_phase is Init) && g2.q_phase is Init,
        forall|si: nat|
            si < ctx.geo().stages ==> (g.slots[si as int] is Uninit
                || g.slots[si as int] is HalfInit || g.slots[si as int] == (TcSlotPhase::Empty {
                ep: 0,
            })) && (g2.slots[si as int] is Uninit || g2.slots[si as int] is HalfInit
                || g2.slots[si as int] == (TcSlotPhase::Empty { ep: 0 })),
    ensures
        tc_inv_smem(ctx, post, g2),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    reveal(tc_inv_smem);
    reveal(spec_smem_write_observed);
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
    assert forall|a: int|
        ctx.arena_base() <= a < ctx.arena_base() + (
        ctx.geo().q_bytes as int) implies #[trigger] tc_smem_fresh(post, a) by {
        assert(tc_smem_fresh(pre, a));
    }
    if ctx.geo().backend == TcBackend::Wgmma {
        let spw = tc_vt_spw(ctx.geo());
        assert forall|d: int, j: int|
            #![trigger tc_swz_half_addr(ctx.vt_base(), d, j)]
            0 <= d < ctx.geo().feat_dim as int && 0 <= j < 64 implies {
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            let strip = d / 16;
            let gw = strip / spw;
            let step_ord = (strip % spw) * 4 + (j / 16);
            &&& 0 <= gw < (ctx.n_threads() / 32) as int
            &&& (step_ord >= g2.vt.warps_done[gw] as int ==> forall|lane: int|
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
                })
        } by {
            let phys = tc_swz_half_addr(ctx.vt_base(), d, j);
            lemma_vt_half_in_arena(ctx, d, j);
            let strip = d / 16;
            let gw = strip / spw;
            let step_ord = (strip % spw) * 4 + (j / 16);
            if spw == 2 {
                assert(0 <= gw < 4);
            } else {
                assert(spw == 1 && gw == strip);
            }
            if step_ord >= g2.vt.warps_done[gw] as int {
                assert forall|lane: int| 0 <= lane < 32 implies {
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
                } by {
                    let u = 32 * gw + lane;
                    if post.threads[u].pc >= ctx.plan.lp.vt_start_pc as nat && post.threads[u].pc
                        < ctx.plan.lp.vt_fence_pc as nat && g2.th[u].iter == g2.vt.iter {
                        assert(u > 0 && smem_byte_writable(
                            pre.vclock[u],
                            pre.tma_acquired[u],
                            pre,
                            phys,
                            false,
                        ) && smem_byte_writable(
                            pre.vclock[u],
                            pre.tma_acquired[u],
                            pre,
                            phys + 1,
                            false,
                        ));
                        assert forall|mb: int| #[trigger]
                            post.barriers.dom().contains(mb) implies !(mb <= phys < mb + 8) && !(mb
                            <= phys + 1 < mb + 8) by {
                            assert(!spans_overlap(
                                ctx.arena_base(),
                                ctx.geo().arena_bytes as nat,
                                mb,
                                8,
                            ));
                        }
                    }
                }
            }
        }
    }
    assert forall|si: nat| si < ctx.geo().stages implies match #[trigger] g2.slots[si as int] {
        TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * ctx.geo().kv_tile_bytes) as int ==> #[trigger] tc_smem_fresh(
                    post,
                    a,
                )
        },
        TcSlotPhase::Empty { ep } => {
            let k0 = ctx.k_slot_addr(si, 0);
            forall|a: int|
                k0 <= a < k0 + (2 * ctx.geo().kv_tile_bytes) as int
                    ==> #[trigger] tc_slot_empty_byte_ok(ctx, post, si, ep, a)
        },
        _ => false,
    } by {
        let k0 = ctx.k_slot_addr(si, 0);
        assert(forall|a: int|
            k0 <= a < k0 + (2 * ctx.geo().kv_tile_bytes) as int ==> #[trigger] tc_smem_fresh(
                post,
                a,
            )) by {
            match g.slots[si as int] {
                TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                    assert forall|a: int|
                        k0 <= a < k0 + (2
                            * ctx.geo().kv_tile_bytes) as int implies #[trigger] tc_smem_fresh(
                        post,
                        a,
                    ) by {
                        assert(tc_smem_fresh(pre, a));
                    }
                },
                TcSlotPhase::Empty { ep } => {
                    assert(ep == 0);
                    assert forall|a: int|
                        k0 <= a < k0 + (2
                            * ctx.geo().kv_tile_bytes) as int implies #[trigger] tc_smem_fresh(
                        post,
                        a,
                    ) by {
                        assert(tc_slot_empty_byte_ok(ctx, pre, si, ep, a));
                    }
                },
                _ => {},
            }
        }
        match g2.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {},
            TcSlotPhase::Empty { ep } => {
                assert(ep == 0);
                assert forall|a: int|
                    k0 <= a < k0 + (2
                        * ctx.geo().kv_tile_bytes) as int implies #[trigger] tc_slot_empty_byte_ok(
                    ctx,
                    post,
                    si,
                    ep,
                    a,
                ) by {
                    assert(tc_smem_fresh(post, a));
                }
            },
            _ => {},
        }
    }
}

/// Isolated smem + pending + events preservation for leader init steps `init_if_pc + 1 .. bar0_pc - 1`.
pub proof fn lemma_init_leader_smem_pending(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, pre, g) && tc_inv_pending(ctx, pre, g) && tc_inv_events(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())
            && ctx.n_threads() > 0,
        ctx.pm.init_if_pc as nat + 1 <= pre.threads[0].pc < (ctx.pm.bar0_pc - 1) as nat,
        post.threads[0].pc == pre.threads[0].pc + 1,
        forall|u: int|
            1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u] && post.vclock[u]
                == pre.vclock[u],
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] post.vclock[u]).len() == ctx.n_threads() && (
            forall|k: int| 0 <= k < ctx.n_threads() ==> post.vclock[u][k] >= pre.vclock[u][k]),
        post.tma_acquired == pre.tma_acquired,
        forall|mb: int| #[trigger]
            post.barriers.dom().contains(mb) ==> !spans_overlap(
                ctx.arena_base(),
                ctx.geo().arena_bytes as nat,
                mb,
                8,
            ),
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            && post.next_bulk_group == pre.next_bulk_group && post.pending_wgmmas
            == pre.pending_wgmmas,
        post.events == pre.events && post.global_ideal == pre.global_ideal,
        g2.vt == g.vt && !g.vt.ready && g2.epi == g.epi && g2.row_scores == g.row_scores && g2.th
            == g.th,
        g.slots.len() == ctx.geo().stages as nat && g2.slots.len() == ctx.geo().stages as nat,
        (g.q_phase is Uninit || g.q_phase is Init) && g2.q_phase is Init,
        forall|si: nat|
            si < ctx.geo().stages ==> (g.slots[si as int] is Uninit
                || g.slots[si as int] is HalfInit || g.slots[si as int] == (TcSlotPhase::Empty {
                ep: 0,
            })) && (g2.slots[si as int] is Uninit || g2.slots[si as int] is HalfInit
                || g2.slots[si as int] == (TcSlotPhase::Empty { ep: 0 })),
    ensures
        tc_inv_smem(ctx, post, g2) && tc_inv_pending(ctx, post, g2) && tc_inv_events(ctx, post, g2),
{
    lemma_init_leader_smem(ctx, pre, post, g, g2);
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        assert(pre.pending_loads.len() == 0) by {
            if pre.pending_loads.len() > 0 {
                let _ = pre.pending_loads[0];
            }
        }
        assert(pre.pending_wgmmas.len() == 0) by {
            if pre.pending_wgmmas.len() > 0 {
                let _ = pre.pending_wgmmas[0];
            }
        }
    }
    assert(tc_inv_events(ctx, post, g2)) by {
        reveal(tc_inv_events);
    }
}

} // verus!
