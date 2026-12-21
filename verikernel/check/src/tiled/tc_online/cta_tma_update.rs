//! Ring-slot updates shared by the prologue and the loop. Transpose PCs only
//! participate in shared-memory visibility on a backend that transposes V.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_exec::*;
use super::cta_tma_issue::*;
use super::cta_tma_kv::*;
use super::cta_tma_tiles::*;
use super::cta_tma_tx::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_kv_load_update(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    info: TcKvIssue,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        !(g.q_phase is ReusedForO),
        info.si < ctx.geo().stages && info.iter < ctx.num_iters() && 0 <= info.dh
            < ctx.geo().d_halves as int,
        tc_c_slot(ctx.geo().stages as nat, info.iter) == info.si && info.iter / (
        ctx.geo().stages as nat) == info.ep,
        pre.threads.len() == ctx.n_threads() && pre.threads[0].pc > ctx.pm.bar0_pc as nat,
        pre.threads[0].pc + 1 < ctx.plan.pcs.loop_exit_pc as nat,
        (pre.threads[0].pc < ctx.pm.loop_hdr_pc as nat) == (pre.threads[0].pc + 1
            < ctx.pm.loop_hdr_pc as nat),
        ctx.geo().backend == TcBackend::Wgmma ==> ({
            let pc = pre.threads[0].pc;
            let lp = &ctx.plan.lp;
            &&& (pc + 1 > lp.vt_bar_post_pc as nat) == (pc > lp.vt_bar_post_pc as nat)
            &&& (pc + 1 >= lp.vt_start_pc as nat && pc + 1 < lp.vt_fence_pc as nat) == (pc
                >= lp.vt_start_pc as nat && pc < lp.vt_fence_pc as nat)
        }),
        tc_kv_slot_pre(g, info) && tc_kv_reuse_ready(ctx, pre, info),
        post == (CtaState {
            threads: pre.threads.update(0, spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)),
            pending_loads: pre.pending_loads.push(info.ld(ctx, pre)),
            wgmma_unfenced_r: post.wgmma_unfenced_r,
            ..pre
        }),
        post.wgmma_unfenced_r.len() == pre.wgmma_unfenced_r.len(),
        pre.pending_stores.len() == 0,
        tc_bar_epoch_of(ctx, g.th[0].iter, pre.threads[0].pc + 1) == tc_bar_epoch_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Block) == tc_hist_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
            CollectiveScope::Block,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Warp) == tc_hist_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
            CollectiveScope::Warp,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Warpgroup)
            == tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc, CollectiveScope::Warpgroup),
    ensures
        g2 == (TcCtaGhost {
            slots: g.slots.update(
                info.si as int,
                TcSlotPhase::Filling {
                    ep: info.ep,
                    iter: info.iter,
                    issued: info.issued() + 1,
                    expect_done: false,
                },
            ),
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
    super::cta_tma_wait_kv::lemma_wait_pcs(ctx);
    let g2 = TcCtaGhost {
        slots: g.slots.update(
            info.si as int,
            TcSlotPhase::Filling {
                ep: info.ep,
                iter: info.iter,
                issued: info.issued() + 1,
                expect_done: false,
            },
        ),
        ..g
    };
    assert(g.th.len() == ctx.n_threads() && g.slots.len() == ctx.geo().stages as nat
        && cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())
        && tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
    }
    lemma_kv_tma_load_barriers(ctx, pre, post, g, g2, info);
    super::cta_tma_smem::lemma_wait_smem_monotone(ctx, pre, post, g, g, 0);
    lemma_geo_byte_sizes(ctx);
    assert(post.pending_loads[pre.pending_loads.len() as int] == info.ld(ctx, pre));
    assert(spans_overlap(
        post.pending_loads[pre.pending_loads.len() as int].smem_addr,
        ctx.geo().kv_half_bytes as nat,
        info.smem_addr(ctx),
        ctx.geo().kv_half_bytes as nat,
    ));
    assert(!smem_free_of_pending_loads(
        post.pending_loads,
        info.smem_addr(ctx),
        ctx.geo().kv_half_bytes as nat,
    ));
    lemma_kv_tma_load_smem(ctx, post, g, g2, info);
    assert(tc_inv_pending(ctx, post, g2)) by {
        lemma_kv_tma_load_ready(ctx, pre, g, info);
        reveal(tc_inv_pending);
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g2,
            #[trigger] post.pending_loads[i],
        ) by {
            if i < pre.pending_loads.len() {
                let pl = pre.pending_loads[i];
                assert(tc_pending_load_ok(ctx, g, pl));
                if pl.mbar_addr != ctx.q_bar_addr() {
                    let (sj, ..) = choose|
                        sj: nat,
                        ep2: nat,
                        it2: nat,
                        iss2: nat,
                        ed2: bool,
                        dh2: int,
                    |
                        sj < ctx.geo().stages && 0 <= dh2 < ctx.geo().d_halves as int
                            && g.slots[sj as int] == (TcSlotPhase::Filling {
                            ep: ep2,
                            iter: it2,
                            issued: iss2,
                            expect_done: ed2,
                        }) && pl.mbar_addr == ctx.full_bar_addr(sj) && pl.generation == ep2
                            && pl.total_bytes == ctx.geo().kv_half_bytes as nat && pl.coords
                            == seq![
                            64 * dh2,
                            (it2 as int) * (ctx.geo().bc as int),
                            ctx.kv_head(),
                            ctx.cta_batch(),
                        ] && ((pl.map_id == ctx.geo().k_map_id && 2 * dh2 < iss2 as int
                            && pl.smem_addr == ctx.k_slot_addr(sj, dh2)) || (pl.map_id
                            == ctx.geo().v_map_id && 2 * dh2 + 1 < iss2 as int && pl.smem_addr
                            == ctx.v_slot_addr(sj, dh2)));
                    assert(g2.slots[sj as int] == (if sj == info.si {
                        TcSlotPhase::Filling {
                            ep: info.ep,
                            iter: info.iter,
                            issued: info.issued() + 1,
                            expect_done: false,
                        }
                    } else {
                        g.slots[sj as int]
                    }));
                }
            }
        }
        assert forall|i: int, j: int| 0 <= i < j < post.pending_loads.len() implies !spans_overlap(
            #[trigger] post.pending_loads[i].smem_addr,
            post.pending_loads[i].total_bytes,
            #[trigger] post.pending_loads[j].smem_addr,
            post.pending_loads[j].total_bytes,
        ) by {
            if j == pre.pending_loads.len() as int {
                assert(post.pending_loads[i] == pre.pending_loads[i]);
            }
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g2,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            let pw = pre.pending_wgmmas[pi];
            assert(tc_pending_wgmma_ok(ctx, g, pw));
            if pw.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@) {
                let cs = choose|cs: nat|
                    cs < ctx.geo().stages && g.slots[cs as int] is Readable && (forall|r: int|
                     #[trigger]
                        pw.smem_rows.contains(r) ==> (ctx.q_wg_smem_base(pw.warpgroup as int) <= r
                            && r + 16 <= ctx.q_wg_smem_base(pw.warpgroup as int) + (
                        ctx.geo().q_wg_bytes as int)) || (ctx.k_slot_addr(cs, 0) <= r && r + 16
                            <= ctx.k_slot_addr(cs, 0) + (ctx.geo().kv_tile_bytes as int)));
                assert(cs != info.si && g2.slots[cs as int] == g.slots[cs as int]);
            }
        }
    }
    lemma_tc_events_cong(ctx, pre, post, g, g2);
    g2
}

pub(super) proof fn lemma_kv_arrival_update(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    si: nat,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        si < ctx.geo().stages,
        pre.threads.len() == ctx.n_threads() && pre.threads[0].pc > ctx.pm.bar0_pc as nat,
        pre.threads[0].pc + 1 < ctx.plan.pcs.loop_exit_pc as nat,
        (pre.threads[0].pc < ctx.pm.loop_hdr_pc as nat) == (pre.threads[0].pc + 1
            < ctx.pm.loop_hdr_pc as nat),
        g.slots[si as int] is Filling && g.slots[si as int]->Filling_issued == (2
            * ctx.geo().d_halves) as nat,
        !g.slots[si as int]->Filling_expect_done,
        ({
            let ep = g.slots[si as int]->Filling_ep;
            let fm = ctx.full_bar_addr(si);
            let n = ctx.n_threads();
            let key = (fm, ep);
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
            let tx = (2 * ctx.geo().kv_tile_bytes) as u32;
            &&& phase::change(pre.barriers[fm], phase::Change::Arrive(tx)) is Some
            &&& post == (CtaState {
                threads: pre.threads.update(0, spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)),
                barriers: pre.barriers.insert(
                    fm,
                    phase::change(pre.barriers[fm], phase::Change::Arrive(tx))->Some_0,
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
        forall|u: int|
            0 <= u < ctx.n_threads() ==> (#[trigger] g.th[u]).slot_laps[si as int]
                <= g.slots[si as int]->Filling_ep,
        tc_bar_epoch_of(ctx, g.th[0].iter, pre.threads[0].pc + 1) == tc_bar_epoch_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Block) == tc_hist_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
            CollectiveScope::Block,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Warp) == tc_hist_of(
            ctx,
            g.th[0].iter,
            pre.threads[0].pc,
            CollectiveScope::Warp,
        ),
        tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc + 1, CollectiveScope::Warpgroup)
            == tc_hist_of(ctx, g.th[0].iter, pre.threads[0].pc, CollectiveScope::Warpgroup),
        ctx.geo().backend == TcBackend::Wgmma ==> ({
            let pc = pre.threads[0].pc;
            let lp = &ctx.plan.lp;
            &&& (pc + 1 > lp.vt_bar_post_pc as nat) == (pc > lp.vt_bar_post_pc as nat)
            &&& (pc + 1 >= lp.vt_start_pc as nat && pc + 1 < lp.vt_fence_pc as nat) == (pc
                >= lp.vt_start_pc as nat && pc < lp.vt_fence_pc as nat)
        }),
    ensures
        ({
            let ep = g.slots[si as int]->Filling_ep;
            let iter = g.slots[si as int]->Filling_iter;
            let rem = tc_pending_rem(pre.pending_loads, ctx.full_bar_addr(si));
            let next_slot = if rem == 0 {
                TcSlotPhase::Readable {
                    ep,
                    iter,
                    arrived: Seq::new(ctx.n_threads(), |_: int| false),
                }
            } else {
                TcSlotPhase::Filling {
                    ep,
                    iter,
                    issued: (2 * ctx.geo().d_halves) as nat,
                    expect_done: true,
                }
            };
            g2 == (TcCtaGhost { slots: g.slots.update(si as int, next_slot), ..g })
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
    super::cta_tma_wait_kv::lemma_wait_pcs(ctx);
    lemma_bar_addrs_disjoint(ctx);
    let ep = g.slots[si as int]->Filling_ep;
    let iter = g.slots[si as int]->Filling_iter;
    let fm = ctx.full_bar_addr(si);
    let rem = tc_pending_rem(pre.pending_loads, fm);
    let next_slot = if rem == 0 {
        TcSlotPhase::Readable { ep, iter, arrived: Seq::new(ctx.n_threads(), |_: int| false) }
    } else {
        TcSlotPhase::Filling {
            ep,
            iter,
            issued: (2 * ctx.geo().d_halves) as nat,
            expect_done: true,
        }
    };
    let g2 = TcCtaGhost { slots: g.slots.update(si as int, next_slot), ..g };
    assert(cta_state_shapes(pre, ctx.n_threads()) && g.th.len() == ctx.n_threads() && g.slots.len()
        == ctx.geo().stages as nat && (forall|u: int|
        0 <= u < ctx.n_threads() ==> (#[trigger] g.th[u]).slot_laps.len()
            == ctx.geo().stages as nat)) by {
        reveal(tc_inv_shapes);
        assert forall|u: int| 0 <= u < ctx.n_threads() implies (#[trigger] g.th[u]).slot_laps.len()
            == ctx.geo().stages as nat by {
            let _ = pre.threads[u];
        }
    }
    assert(pre.barriers.dom().contains(fm)) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_slot_ok(ctx, pre, g, si));
    }
    assert(tc_inv_shapes(ctx, post, g2)) by {
        reveal(tc_inv_shapes);
    }
    lemma_kv_expect_tx_barriers(ctx, pre, post, g, g2, si);
    super::cta_tma_issue::lemma_kv_expect_tx_smem(ctx, pre, g, g2, si);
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
            if pl.mbar_addr == fm {
                if rem == 0 {
                    lemma_pending_rem_pos_of_elem(pre.pending_loads, i, fm);
                }
                let (sj, ep2, it2, iss2, ed2, dh2) = choose|
                    sj: nat,
                    ep2: nat,
                    it2: nat,
                    iss2: nat,
                    ed2: bool,
                    dh2: int,
                |
                    sj < ctx.geo().stages && 0 <= dh2 < ctx.geo().d_halves as int
                        && g.slots[sj as int] == (TcSlotPhase::Filling {
                        ep: ep2,
                        iter: it2,
                        issued: iss2,
                        expect_done: ed2,
                    }) && pl.mbar_addr == ctx.full_bar_addr(sj) && pl.generation == ep2
                        && pl.total_bytes == ctx.geo().kv_half_bytes as nat && pl.coords == seq![
                        64 * dh2,
                        (it2 as int) * (ctx.geo().bc as int),
                        ctx.kv_head(),
                        ctx.cta_batch(),
                    ] && ((pl.map_id == ctx.geo().k_map_id && 2 * dh2 < iss2 as int && pl.smem_addr
                        == ctx.k_slot_addr(sj, dh2)) || (pl.map_id == ctx.geo().v_map_id && 2 * dh2
                        + 1 < iss2 as int && pl.smem_addr == ctx.v_slot_addr(sj, dh2)));
                assert(sj == si && g2.slots[si as int] == (TcSlotPhase::Filling {
                    ep,
                    iter,
                    issued: (2 * ctx.geo().d_halves) as nat,
                    expect_done: true,
                }));
            }
        }
        assert forall|pi: int| 0 <= pi < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g2,
            #[trigger] post.pending_wgmmas[pi],
        ) by {
            let pw = pre.pending_wgmmas[pi];
            assert(tc_pending_wgmma_ok(ctx, g, pw));
            if pw.d_reg_ids == regf32_seq_set(ctx.plan.lp.s_regs@) {
                let cs = choose|cs: nat|
                    cs < ctx.geo().stages && g.slots[cs as int] is Readable && (forall|r: int|
                     #[trigger]
                        pw.smem_rows.contains(r) ==> (ctx.q_wg_smem_base(pw.warpgroup as int) <= r
                            && r + 16 <= ctx.q_wg_smem_base(pw.warpgroup as int) + (
                        ctx.geo().q_wg_bytes as int)) || (ctx.k_slot_addr(cs, 0) <= r && r + 16
                            <= ctx.k_slot_addr(cs, 0) + (ctx.geo().kv_tile_bytes as int)));
                assert(cs != si && g2.slots[cs as int] == g.slots[cs as int]);
            }
        }
    }
    lemma_tc_events_cong(ctx, pre, post, g, g2);
    g2
}

} // verus!
