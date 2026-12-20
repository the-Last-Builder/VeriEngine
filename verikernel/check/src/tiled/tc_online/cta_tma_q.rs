//! Q load readiness, barrier accounting and shared-memory preservation.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_inv_frame::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_tma_exec::*;
pub use super::cta_tma_tiles::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Prove Q-tile `(w, dh)` TMA load preconditions and `PendingTmaLoad` readiness.
pub proof fn lemma_q_tma_load_ready(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    w: int,
    dh: int,
) -> (ld: PendingTmaLoad)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        !g.vt.ready,
        0 <= w < ctx.geo().n_wgs as int && 0 <= dh < ctx.geo().d_halves as int,
        pre.threads.len() == ctx.n_threads(),
        pre.threads[0].pc > ctx.pm.bar0_pc as nat && pre.threads[0].pc
            < ctx.pm.q_load_end_pc as nat,
        ({
            let issued = (w * (ctx.geo().d_halves as int) + dh) as nat;
            (issued == 0 && g.q_phase is Init) || (issued > 0 && g.q_phase == (TcQPhase::Filling {
                issued,
                expect_done: false,
            }))
        }),
    ensures
        ld == (PendingTmaLoad {
            issuer: 0nat,
            issue_pc: pre.threads[0].pc,
            map_id: ctx.geo().q_map_id,
            smem_addr: ctx.q_tile_addr(w, dh),
            total_bytes: 8192nat,
            remaining_bytes: 8192nat,
            mbar_addr: ctx.q_bar_addr(),
            generation: 0nat,
            coords: seq![64 * dh, ctx.q_cta_row0() + 64 * w, ctx.cta_head(), ctx.cta_batch()],
        }),
        ctx.geo().q_map_id < ctx.l.tensor_maps@.len(),
        ({
            let m = ctx.l.tensor_maps@[ctx.geo().q_map_id as int];
            let d = buffer_dtype_at(&ctx.s, m.buf_id as int);
            let sh = buffer_shape(&ctx.s, &ctx.inp, m.buf_id as int);
            &&& tma_param_holds_map(
                &ctx.l,
                ctx.members()[0],
                ctx.geo().q_map_id,
                ctx.members()[0].params_u64[ctx.geo().q_param_id] as int,
            )
            &&& readable_buffer(&ctx.s, m.buf_id as int)
            &&& tma_box_bytes(d, m.box_dims@, m.elem_strides@) == 8192nat
            &&& tma_box_in_bounds(sh, ld.coords, m.box_dims@, m.elem_strides@)
            &&& smem_span_bound(&ctx.l, ctx.place(), ld.smem_addr, 8192nat)
            &&& ld.smem_addr % (tma_swizzle_align(m.swizzle) as int) == 0
            &&& smem_free_of_pending_loads(pre.pending_loads, ld.smem_addr, 8192nat)
            &&& smem_free_of_unread_stores(pre.pending_stores, ld.smem_addr, 8192nat)
            &&& smem_free_of_pending_wgmma(pre.pending_wgmmas, ld.smem_addr, 8192nat)
            &&& (forall|a: int|
                ld.smem_addr <= a < ld.smem_addr + 8192 ==> #[trigger] smem_byte_writable(
                    pre.vclock[0],
                    pre.tma_acquired[0],
                    pre,
                    a,
                    true,
                ))
            &&& barrier_visible_to(pre, 0, ctx.q_bar_addr())
            &&& pre.barriers[ctx.q_bar_addr()].generation == 0nat
            &&& pre.pending_wgmmas.len() == 0
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_cta_ctx_coords(ctx);
    lemma_cta_regions_valid(ctx);
    lemma_bar_addrs_disjoint(ctx);
    lemma_geo_byte_sizes(ctx);
    let geo = ctx.geo();
    let sp = ctx.sp();
    let issued = (w * (geo.d_halves as int) + dh) as nat;
    assert(tmap_4d_ok(&ctx.l, geo.q_param_id, geo.q_map_id, sp.q_buf, 64) && readable_buffer(
        &ctx.s,
        sp.q_buf as int,
    ) && (sp.q_buf as int) < ctx.s.domain.buffers@.len()
        && ctx.s.domain.buffers@[sp.q_buf as int].dtype == Storage::Bf16 && buffer_shape(
        &ctx.s,
        &ctx.inp,
        sp.q_buf as int,
    ) == seq![geo.batch as int, geo.heads as int, geo.seq_len as int, geo.feat_dim as int]) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
        reveal(TcOnlineSpec::valid);
        assert(buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int) =~= seq![
            geo.batch as int,
            geo.heads as int,
            geo.seq_len as int,
            geo.feat_dim as int,
        ]);
    }
    lemma_tmap_4d_facts(ctx, geo.q_param_id, geo.q_map_id, sp.q_buf, 64);
    let addr = ctx.q_tile_addr(w, dh);
    let coords = seq![64 * dh, ctx.q_cta_row0() + 64 * w, ctx.cta_head(), ctx.cta_batch()];
    let ld = PendingTmaLoad {
        issuer: 0nat,
        issue_pc: pre.threads[0].pc,
        map_id: geo.q_map_id,
        smem_addr: addr,
        total_bytes: 8192nat,
        remaining_bytes: 8192nat,
        mbar_addr: ctx.q_bar_addr(),
        generation: 0nat,
        coords,
    };
    lemma_q_tile_geom(ctx, w, dh);
    super::cta_tma_tiles::lemma_box_bounds(
        buffer_shape(&ctx.s, &ctx.inp, sp.q_buf as int),
        coords,
        64,
    );
    assert(barrier_visible_to(pre, 0, ctx.q_bar_addr()) && pre.barriers[ctx.q_bar_addr()].generation
        == 0nat && forall|mb: int| #[trigger]
        pre.barriers.dom().contains(mb) ==> mb == ctx.q_bar_addr() || exists|si: nat|
            si < geo.stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(si))) by {
        reveal(tc_inv_barriers);
        assert(tc_bar_thread_ok(ctx, pre, g, 0));
    }
    assert(pre.pending_stores.len() == 0 && pre.pending_wgmmas.len() == 0
        && smem_free_of_pending_loads(pre.pending_loads, addr, 8192nat)) by {
        reveal(tc_inv_pending);
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies !spans_overlap(
            (#[trigger] pre.pending_loads[i]).smem_addr,
            pre.pending_loads[i].total_bytes,
            addr,
            8192nat,
        ) by {
            let pl = pre.pending_loads[i];
            assert(tc_pending_load_ok(ctx, g, pl));
            lemma_pending_q_span(ctx, g, pl);
        }
        if pre.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
        }
        if pre.pending_wgmmas.len() > 0 {
            assert(tc_pending_wgmma_ok(ctx, g, pre.pending_wgmmas[0]));
            // Only the second stage can use a pending group before Q is ready.
            assert(!g.vt.ready);
        }
    }
    assert forall|a: int| addr <= a < addr + 8192 implies #[trigger] smem_byte_writable(
        pre.vclock[0],
        pre.tma_acquired[0],
        pre,
        a,
        true,
    ) by {
        assert(tc_smem_fresh(pre, a)) by {
            reveal(tc_inv_smem);
            let _ = ctx.q_tile_addr(w, dh);
        }
        assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies !(mb <= a < mb
            + 8) by {
            if mb != ctx.q_bar_addr() {
                let si = choose|si: nat|
                    si < geo.stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(
                        si,
                    ));
                assert(!spans_overlap(
                    ctx.arena_base(),
                    geo.arena_bytes as nat,
                    ctx.full_bar_addr(si),
                    8,
                ) && !spans_overlap(
                    ctx.arena_base(),
                    geo.arena_bytes as nat,
                    ctx.empty_bar_addr(si),
                    8,
                ));
            }
        }
    }
    ld
}

/// Isolated `tc_inv_barriers` update for Q-tile `TmaLoadG2S`.
proof fn lemma_q_tma_load_barriers(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    ld: PendingTmaLoad,
)
    requires
        ctx.wf(),
        tc_inv_barriers(ctx, pre, g) && tc_inv_pending(ctx, pre, g),
        pre.threads.len() == ctx.n_threads() && post.threads.len() == ctx.n_threads(),
        pre.threads[0].pc > ctx.pm.bar0_pc as nat && post.threads[0].pc == pre.threads[0].pc + 1,
        forall|u: int| 1 <= u < ctx.n_threads() ==> post.threads[u] == pre.threads[u],
        g.th.len() == ctx.n_threads() && g2.th == g.th && g2.slots == g.slots,
        ld.mbar_addr == ctx.q_bar_addr() && ld.remaining_bytes == 8192nat,
        post.pending_loads == pre.pending_loads.push(ld),
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner
            && post.barrier_released == pre.barrier_released && post.barrier_release_clock
            == pre.barrier_release_clock && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.barrier_phase_tma == pre.barrier_phase_tma && post.vclock == pre.vclock
            && post.tma_acquired == pre.tma_acquired && post.consumer_cursor == pre.consumer_cursor,
        (g.q_phase is Init && g2.q_phase == (TcQPhase::Filling {
            issued: 1nat,
            expect_done: false,
        })) || (g.q_phase is Filling && !g.q_phase->Filling_expect_done && g2.q_phase == (
        TcQPhase::Filling { issued: g.q_phase->Filling_issued + 1, expect_done: false })),
    ensures
        tc_inv_barriers(ctx, post, g2),
{
    hide(tc_c_slot);
    hide(tc_unarrived_count);
    hide(tma_has_acquired);
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_bar_addrs_disjoint(ctx);
    let qb = ctx.q_bar_addr();
    lemma_pending_rem_push(pre.pending_loads, ld, qb);
    if g.q_phase is Init {
        assert forall|i: int| 0 <= i < pre.pending_loads.len() implies (
        #[trigger] pre.pending_loads[i]).mbar_addr != qb by {
            reveal(tc_inv_pending);
            assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
        }
        lemma_pending_rem_zero_no_mb(pre.pending_loads, qb);
    }
    assert forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        si < ctx.geo().stages implies tc_pending_rem(post.pending_loads, ctx.full_bar_addr(si))
        == tc_pending_rem(pre.pending_loads, ctx.full_bar_addr(si)) by {
        lemma_pending_rem_push(pre.pending_loads, ld, ctx.full_bar_addr(si));
        assert(ctx.full_bar_addr(si) != qb);
    }
    reveal(tc_inv_barriers);
    assert forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        #![trigger g2.slots[si as int]]
        #![trigger tc_bar_slot_ok(ctx, post, g2, si)]
        si < ctx.geo().stages implies tc_bar_slot_ok(ctx, post, g2, si) by {
        assert(tc_bar_slot_ok(ctx, pre, g, si));
    }
    assert forall|u: int|
        #![trigger g2.th[u]]
        #![trigger post.threads[u]]
        #![trigger tc_bar_thread_ok(ctx, post, g2, u)]
        0 <= u < ctx.n_threads() implies tc_bar_thread_ok(ctx, post, g2, u) by {
        assert(tc_bar_thread_ok(ctx, pre, g, u));
    }
}

/// The newly issued ordinal is pending. Later tiles stay fresh.
proof fn lemma_q_tma_load_smem(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    w: int,
    dh: int,
)
    requires
        ctx.wf(),
        tc_inv_smem(ctx, st, g),
        0 <= w < ctx.geo().n_wgs as int,
        0 <= dh < ctx.geo().d_halves as int,
        !smem_free_of_pending_loads(st.pending_loads, ctx.q_tile_addr(w, dh), 8192),
        ({
            let issued = (w * (ctx.geo().d_halves as int) + dh) as nat;
            &&& ((issued == 0 && g.q_phase is Init) || (issued > 0 && g.q_phase == (
            TcQPhase::Filling { issued, expect_done: false })))
            &&& g2 == (TcCtaGhost {
                q_phase: TcQPhase::Filling { issued: issued + 1, expect_done: false },
                ..g
            })
        }),
    ensures
        tc_inv_smem(ctx, st, g2),
{
    hide(tc_q_tile_ok);
    hide(tc_kv_tile_ok);
    hide(tc_slot_readable_reads_ok);
    lemma_q_tile_geom(ctx, w, dh);
    let geo = ctx.geo();
    let issued = w * (geo.d_halves as int) + dh;
    reveal(tc_inv_smem);
    assert forall|i: int, j: int|
        #![trigger ctx.q_tile_addr(i, j)]
        0 <= i < geo.n_wgs as int && 0 <= j < geo.d_halves as int implies {
        let base = ctx.q_tile_addr(i, j);
        let idx = i * (geo.d_halves as int) + j;
        &&& (idx < issued + 1 && smem_free_of_pending_loads(st.pending_loads, base, 8192)
            ==> tc_q_tile_ok(ctx, st, i, j))
        &&& (idx >= issued + 1 ==> forall|a: int|
            base <= a < base + 8192 ==> #[trigger] tc_smem_fresh(st, a))
    } by {
        lemma_q_tile_geom(ctx, i, j);
        if i * (geo.d_halves as int) + j == issued {
            assert(ctx.q_tile_addr(i, j) == ctx.q_tile_addr(w, dh));
        }
    }
}

/// Preserve clauses 1..5 across a Q-tile `TmaLoadG2S` step on thread 0.
pub proof fn lemma_q_tma_load_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
    dh: int,
) -> (g2: TcCtaGhost)
    requires
        ctx.wf(),
        tc_cta_inv(ctx, pre, g),
        !g.vt.ready,
        0 <= w < ctx.geo().n_wgs as int && 0 <= dh < ctx.geo().d_halves as int,
        pre.threads.len() == ctx.n_threads(),
        pre.threads[0].pc > ctx.pm.bar0_pc as nat && pre.threads[0].pc
            < ctx.pm.q_load_end_pc as nat,
        ({
            let issued = (w * (ctx.geo().d_halves as int) + dh) as nat;
            let ld = PendingTmaLoad {
                issuer: 0nat,
                issue_pc: pre.threads[0].pc,
                map_id: ctx.geo().q_map_id,
                smem_addr: ctx.q_tile_addr(w, dh),
                total_bytes: 8192nat,
                remaining_bytes: 8192nat,
                mbar_addr: ctx.q_bar_addr(),
                generation: 0nat,
                coords: seq![64 * dh, ctx.q_cta_row0() + 64 * w, ctx.cta_head(), ctx.cta_batch()],
            };
            &&& ((issued == 0 && g.q_phase is Init) || (issued > 0 && g.q_phase == (
            TcQPhase::Filling { issued, expect_done: false })))
            &&& post == (CtaState {
                threads: pre.threads.update(0, spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)),
                pending_loads: pre.pending_loads.push(ld),
                wgmma_unfenced_r: post.wgmma_unfenced_r,
                ..pre
            })
            &&& post.wgmma_unfenced_r.len() == pre.wgmma_unfenced_r.len()
        }),
    ensures
        g2 == (TcCtaGhost {
            q_phase: TcQPhase::Filling {
                issued: (w * (ctx.geo().d_halves as int) + dh + 1) as nat,
                expect_done: false,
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
    lemma_q_tile_geom(ctx, w, dh);
    let geo = ctx.geo();
    let issued = (w * (geo.d_halves as int) + dh) as nat;
    let ld = PendingTmaLoad {
        issuer: 0nat,
        issue_pc: pre.threads[0].pc,
        map_id: geo.q_map_id,
        smem_addr: ctx.q_tile_addr(w, dh),
        total_bytes: 8192nat,
        remaining_bytes: 8192nat,
        mbar_addr: ctx.q_bar_addr(),
        generation: 0nat,
        coords: seq![64 * dh, ctx.q_cta_row0() + 64 * w, ctx.cta_head(), ctx.cta_batch()],
    };
    let g2 = TcCtaGhost {
        q_phase: TcQPhase::Filling { issued: issued + 1, expect_done: false },
        ..g
    };
    assert(g.th.len() == ctx.n_threads() && g.slots.len() == ctx.geo().stages as nat
        && tc_inv_shapes(ctx, post, g2)) by {
        assert(g.th[0].iter == 0) by {
            reveal(tc_inv_threads);
            let _ = pre.threads[0];
        }
        reveal(tc_inv_shapes);
    }
    lemma_q_tma_load_barriers(ctx, pre, post, g, g2, ld);
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())) by {
        reveal(tc_inv_shapes);
    }
    super::cta_tma_smem::lemma_wait_smem_monotone(ctx, pre, post, g, g, 0);
    assert(post.pending_loads[pre.pending_loads.len() as int] == ld);
    assert(!smem_free_of_pending_loads(post.pending_loads, ld.smem_addr, 8192));
    lemma_q_tma_load_smem(ctx, post, g, g2, w, dh);
    lemma_bar_addrs_disjoint(ctx);
    assert(tc_inv_pending(ctx, post, g2)) by {
        reveal(tc_inv_pending);
        if pre.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
        }
        assert forall|i: int| 0 <= i < post.pending_wgmmas.len() implies tc_pending_wgmma_ok(
            ctx,
            g2,
            #[trigger] post.pending_wgmmas[i],
        ) by {
            let pw = pre.pending_wgmmas[i];
            assert(post.pending_wgmmas[i] == pw);
            assert(tc_pending_wgmma_ok(ctx, g, pw));
            assert(!(g.q_phase is Ready));
            assert(pw.d_reg_ids != regf32_seq_set(ctx.plan.lp.s_regs@));
        }
        assert forall|i: int| 0 <= i < post.pending_loads.len() implies tc_pending_load_ok(
            ctx,
            g2,
            #[trigger] post.pending_loads[i],
        ) by {
            if i < pre.pending_loads.len() {
                let pl = pre.pending_loads[i];
                assert(tc_pending_load_ok(ctx, g, pl));
                if pl.mbar_addr == ctx.q_bar_addr() {
                    lemma_pending_q_span(ctx, g, pl);
                    assert(g.q_phase is Filling && g.q_phase->Filling_issued == issued);
                    let (w2, dh2) = choose|w2: int, dh2: int|
                        0 <= w2 < geo.n_wgs as int && 0 <= dh2 < geo.d_halves as int && w2 * (
                        geo.d_halves as int) + dh2 < issued as int && pl.smem_addr
                            == ctx.q_tile_addr(w2, dh2) && pl.coords == seq![
                            64 * dh2,
                            ctx.q_cta_row0() + 64 * w2,
                            ctx.cta_head(),
                            ctx.cta_batch(),
                        ];
                    assert(w2 * (geo.d_halves as int) + dh2 < (issued + 1) as int);
                }
            } else {
                assert(post.pending_loads[i] == ld);
            }
        }
        assert forall|i: int, j: int| 0 <= i < j < post.pending_loads.len() implies !spans_overlap(
            #[trigger] post.pending_loads[i].smem_addr,
            post.pending_loads[i].total_bytes,
            #[trigger] post.pending_loads[j].smem_addr,
            post.pending_loads[j].total_bytes,
        ) by {
            if j == pre.pending_loads.len() as int {
                assert(post.pending_loads[j] == ld);
                assert(post.pending_loads[i] == pre.pending_loads[i]);
                assert(tc_pending_load_ok(ctx, g, pre.pending_loads[i]));
                lemma_pending_q_span(ctx, g, pre.pending_loads[i]);
            }
        }
    }
    lemma_tc_events_cong(ctx, pre, post, g, g2);
    g2
}

} // verus!
