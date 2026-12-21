//! Readiness and preservation proofs for `MbarrierArriveExpectTx(q_bar, q_bytes)`.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_tiles::*;
use super::plan_extract::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Readiness for `MbarrierArriveExpectTx(q_bar, q_bytes)`.
pub proof fn lemma_q_expect_tx_ready(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && pre.threads[0].pc > ctx.pm.bar0_pc as nat,
        g.q_phase == (TcQPhase::Filling {
            issued: (ctx.geo().n_wgs * ctx.geo().d_halves) as nat,
            expect_done: false,
        }),
    ensures
        ctx.geo().q_bytes <= 1048575,
        barrier_visible_to(pre, 0, ctx.q_bar_addr()),
        phase::change(
            pre.barriers[ctx.q_bar_addr()],
            phase::Change::Arrive(ctx.geo().q_bytes),
        ) is Some,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_geo_byte_sizes(ctx);
    reveal(tc_inv_barriers);
    assert(tc_bar_thread_ok(ctx, pre, g, 0));
}

/// Isolated `tc_inv_barriers` update for `MbarrierArriveExpectTx(q_bar, q_bytes)`.
proof fn lemma_q_expect_tx_barriers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g),
        cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads()),
        g.th.len() == ctx.n_threads() && g2.th == g.th && g.slots.len() == ctx.geo().stages as nat
            && g2.slots == g.slots,
        pre.threads[0].pc == (ctx.pm.q_load_end_pc - 1) as nat && post.threads[0].pc
            == ctx.pm.q_load_end_pc as nat,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        g.q_phase == (TcQPhase::Filling {
            issued: (ctx.geo().n_wgs * ctx.geo().d_halves) as nat,
            expect_done: false,
        }),
        g2.q_phase == (if tc_pending_rem(pre.pending_loads, ctx.q_bar_addr()) == 0 {
            TcQPhase::Ready
        } else {
            TcQPhase::Filling {
                issued: (ctx.geo().n_wgs * ctx.geo().d_halves) as nat,
                expect_done: true,
            }
        }),
        ({
            let qb = ctx.q_bar_addr();
            let n = ctx.n_threads();
            let key = (qb, 0nat);
            let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                pre.barrier_phase_vclock[key]
            } else {
                Seq::new(n, |_: int| 0nat)
            };
            let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                pre.barrier_phase_tma[key]
            } else {
                Map::empty()
            };
            &&& phase::change(pre.barriers[qb], phase::Change::Arrive(ctx.geo().q_bytes)) is Some
            &&& post.barriers == pre.barriers.insert(
                qb,
                phase::change(pre.barriers[qb], phase::Change::Arrive(ctx.geo().q_bytes))->Some_0,
            )
            &&& post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released
            &&& post.barrier_release_clock == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock.insert(
                key,
                vclock_max_two(prev_pvc, pre.vclock[0]),
            )
            &&& post.barrier_phase_tma == pre.barrier_phase_tma.insert(
                key,
                map_max_nat(prev_pacq, pre.tma_acquired[0]),
            )
            &&& post.vclock == pre.vclock.update(0, vclock_tick(pre.vclock[0], 0))
            &&& post.pending_loads == pre.pending_loads
            &&& post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor
        }),
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    hide(tc_c_slot);
    hide(tc_pending_rem);
    hide(tma_has_acquired);
    hide(tc_unarrived_count);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let qb = ctx.q_bar_addr();
    reveal(tc_inv_barriers);
    assert forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        #![trigger g2.slots[si as int]]
        #![trigger tc_bar_slot_ok(ctx, post, g2, si)]
        si < geo.stages implies tc_bar_slot_ok(ctx, post, g2, si) by {
        assert(ctx.full_bar_addr(si) != qb && ctx.empty_bar_addr(si) != qb && tc_bar_slot_ok(
            ctx,
            pre,
            g,
            si,
        ));
    }
    assert forall|u: int|
        #![trigger g2.th[u]]
        #![trigger post.threads[u]]
        #![trigger tc_bar_thread_ok(ctx, post, g2, u)]
        0 <= u < ctx.n_threads() implies tc_bar_thread_ok(ctx, post, g2, u) by {
        assert(tc_bar_thread_ok(ctx, pre, g, u));
        if post.threads[u].pc > ctx.plan.pcs.bar0_pc as nat {
            assert(barrier_visible_to(pre, u, qb));
            assert forall|si: nat|
                #![trigger ctx.full_bar_addr(si)]
                si < geo.stages implies barrier_visible_to(post, u, ctx.full_bar_addr(si))
                && barrier_visible_to(post, u, ctx.empty_bar_addr(si)) by {
                assert(barrier_visible_to(pre, u, ctx.full_bar_addr(si)) && barrier_visible_to(
                    pre,
                    u,
                    ctx.empty_bar_addr(si),
                ));
            }
        }
    }
}

/// With zero debt every issued Q tile is complete, even if ring loads remain pending.
proof fn lemma_q_expect_tx_smem(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, st, g),
        tc_inv_pending(ctx, st, g),
        g.q_phase == (TcQPhase::Filling {
            issued: (ctx.geo().n_wgs * ctx.geo().d_halves) as nat,
            expect_done: false,
        }),
        g2 == (TcCtaGhost {
            q_phase: if tc_pending_rem(st.pending_loads, ctx.q_bar_addr()) == 0 {
                TcQPhase::Ready
            } else {
                TcQPhase::Filling {
                    issued: (ctx.geo().n_wgs * ctx.geo().d_halves) as nat,
                    expect_done: true,
                }
            },
            ..g
        }),
    ensures
        tc_inv_smem(ctx, st, g2),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    reveal(tc_inv_smem);
    if g2.q_phase is Ready {
        let qb = ctx.q_bar_addr();
        let geo = ctx.geo();
        assert forall|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh
                < geo.d_halves as int implies #[trigger] tc_q_tile_ok(ctx, st, w, dh) by {
            let base = ctx.q_tile_addr(w, dh);
            super::cta_tma_tiles::lemma_q_tile_geom(ctx, w, dh);
            assert forall|i: int| 0 <= i < st.pending_loads.len() implies !spans_overlap(
                #[trigger] st.pending_loads[i].smem_addr,
                st.pending_loads[i].total_bytes,
                base,
                8192,
            ) by {
                reveal(tc_inv_pending);
                let pl = st.pending_loads[i];
                assert(tc_pending_load_ok(ctx, g, pl));
                if pl.mbar_addr == qb {
                    lemma_pending_rem_pos_of_elem(st.pending_loads, i, qb);
                }
                super::cta_tma_tiles::lemma_pending_q_span(ctx, g, pl);
            }
            assert(smem_free_of_pending_loads(st.pending_loads, base, 8192));
        }
    }
}

/// Preserve clauses 1..5 across `MbarrierArriveExpectTx(q_bar, q_bytes)`.
pub proof fn lemma_q_expect_tx_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        pre.threads.len() == ctx.n_threads(),
        pre.threads[0].pc == (ctx.pm.q_load_end_pc - 1) as nat,
        g.q_phase == (TcQPhase::Filling {
            issued: (ctx.geo().n_wgs * ctx.geo().d_halves) as nat,
            expect_done: false,
        }),
        ({
            let qb = ctx.q_bar_addr();
            let n = ctx.n_threads();
            let key = (qb, 0nat);
            let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
                pre.barrier_phase_vclock[key]
            } else {
                Seq::new(n, |_: int| 0nat)
            };
            let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
                pre.barrier_phase_tma[key]
            } else {
                Map::empty()
            };
            &&& phase::change(pre.barriers[qb], phase::Change::Arrive(ctx.geo().q_bytes)) is Some
            &&& post == (CtaState {
                threads: pre.threads.update(0, spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)),
                barriers: pre.barriers.insert(
                    qb,
                    phase::change(
                        pre.barriers[qb],
                        phase::Change::Arrive(ctx.geo().q_bytes),
                    )->Some_0,
                ),
                barrier_phase_vclock: pre.barrier_phase_vclock.insert(
                    key,
                    vclock_max_two(prev_pvc, pre.vclock[0]),
                ),
                barrier_phase_tma: pre.barrier_phase_tma.insert(
                    key,
                    map_max_nat(prev_pacq, pre.tma_acquired[0]),
                ),
                vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
                wgmma_unfenced_r: post.wgmma_unfenced_r,
                ..pre
            })
            &&& post.wgmma_unfenced_r.len() == pre.wgmma_unfenced_r.len()
        }),
    ensures
        g2 == (TcCtaGhost {
            q_phase: if tc_pending_rem(pre.pending_loads, ctx.q_bar_addr()) == 0 {
                TcQPhase::Ready
            } else {
                TcQPhase::Filling {
                    issued: (ctx.geo().n_wgs * ctx.geo().d_halves) as nat,
                    expect_done: true,
                }
            },
            ..g
        }),
        tc_inv_shapes(ctx, post, g2),
        tc_inv_barriers(ctx, post, g2),
        tc_inv_smem(ctx, post, g2),
        tc_inv_pending(ctx, post, g2),
        tc_inv_events(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    let qb = ctx.q_bar_addr();
    let total = (ctx.geo().n_wgs * ctx.geo().d_halves) as nat;
    let rem = tc_pending_rem(pre.pending_loads, qb);
    let g2 = TcCtaGhost {
        q_phase: if rem == 0 {
            TcQPhase::Ready
        } else {
            TcQPhase::Filling { issued: total, expect_done: true }
        },
        ..g
    };
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == ctx.geo().stages as nat && tc_inv_shapes(ctx, post, g2)) by {
        assert(g.th[0].iter == 0) by {
            reveal(tc_inv_threads);
            let _ = pre.threads[0];
        }
        reveal(tc_inv_shapes);
    }
    assert(cta_state_shapes(post, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    assert(pre.barriers.dom().contains(ctx.q_bar_addr())) by {
        reveal(tc_inv_barriers);
    }
    lemma_q_expect_tx_barriers(ctx, pre, post, g, g2);
    lemma_q_expect_tx_smem(ctx, pre, g, g2);
    lemma_bar_addrs_disjoint(ctx);
    assert(post.barriers.dom() =~= pre.barriers.dom());
    super::cta_tma_smem::lemma_wait_smem_monotone(ctx, pre, post, g2, g2, 0);
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g2,
            #[trigger] post.pending_loads[i],
        ) by {
            let pl = pre.pending_loads[i];
            assert(tc_pending_load_ok(ctx, g, pl));
            if rem == 0 && pl.mbar_addr == qb {
                lemma_pending_rem_pos_of_elem(pre.pending_loads, i, qb);
            }
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g2,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            assert(tc_pending_wgmma_ok(ctx, g, pre.pending_wgmmas[pi]));
        }
    }
    lemma_tc_events_cong(ctx, pre, post, g, g2);
    g2
}

} // verus!
