//! First 5 opaque clauses (`shapes`, `barriers`, `smem`, `pending`, `events`)
//! of the CTA inductive invariant `tc_cta_inv(ctx, st, g)` for two-stage
//! tensor-core online rowwise rescaling across Hopper and Blackwell.
use super::cta_ctx::*;
pub use super::cta_inv_base::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::global_effects::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Clause 1: State shapes, well-formedness, `row_scores`, `bar_epoch`, branch history, and `mem`.
#[verifier::opaque]
pub open spec fn tc_inv_shapes(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let n_tiles = (geo.n_wgs * geo.d_halves) as nat;
    &&& cta_state_shapes(st, n)
    &&& g.slots.len() == geo.stages as nat
    &&& g.th.len() == n
    &&& g.row_scores.len() == geo.br as nat
    &&& g.vt.warps_done.len() == n / 32 && g.vt.fenced.len() == n
    &&& g.epi.warps_done.len() == n / 32 && g.epi.fenced.len() == n
    &&& g.epi.store_read.len() == n_tiles && g.epi.store_retired.len() == n_tiles
    &&& g.epi.store_ev_base.len() == n_tiles
    &&& st.wg_reg_cap == Map::<nat, nat>::empty()
    &&& (forall|r_loc: int|
        0 <= r_loc < geo.br as int ==> {
            &&& (#[trigger] g.row_scores[r_loc]).len() == ctx.kv_limit()
            &&& (forall|j: int|
                0 <= j < ctx.kv_limit() ==> #[trigger] tc_scaled_score(
                    geo.feat_dim,
                    ctx.row_dot(ctx.q_cta_row0() + r_loc, j),
                    g.row_scores[r_loc][j],
                ))
        })
    &&& (forall|t: int|
        #![trigger st.threads[t]]
        0 <= t < n ==> {
            let th = st.threads[t];
            let gt = g.th[t];
            &&& th.pc < ctx.lines().len()
            &&& spec_state_well_formed(th)
            &&& spec_state_reg_counts_match(th, &ctx.p)
            &&& gt.iter <= ctx.num_iters()
            &&& gt.slot_laps.len() == geo.stages as nat && gt.empty_laps.len() == geo.stages as nat
            &&& gt.s1_dots.len() == geo.s_reg_count() && gt.s_scaled.len() == geo.s_reg_count()
            &&& gt.p_f32.len() == geo.s_reg_count() && gt.p_bf16.len() == geo.s_reg_count()
            &&& gt.o_acc.len() == geo.o_reg_count() && gt.o_tile.len() == geo.o_reg_count()
            &&& gt.o_norm_f32.len() == geo.o_reg_count() && gt.o_out_bf16.len() == geo.o_reg_count()
            &&& st.bar_epoch[t] == tc_bar_epoch_of(ctx, gt.iter, th.pc)
            &&& st.block_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Block,
            )
            &&& st.warp_branch_history[t] == tc_hist_of(ctx, gt.iter, th.pc, CollectiveScope::Warp)
            &&& st.wg_branch_history[t] == tc_hist_of(
                ctx,
                gt.iter,
                th.pc,
                CollectiveScope::Warpgroup,
            )
            &&& (t > 0 ==> th.mem == ctx.mem)
            &&& (t == 0 && (forall|ti: int|
                0 <= ti < n_tiles ==> !#[trigger] g.epi.store_retired[ti]) ==> th.mem == ctx.mem)
        })
}

/// Per-slot KV ring barrier clause of `tc_inv_barriers`.
pub open spec fn tc_bar_slot_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, si: nat) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let released = st.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat;
    let fm = ctx.full_bar_addr(si);
    let em = ctx.empty_bar_addr(si);
    match g.slots[si as int] {
        TcSlotPhase::Uninit => !st.barriers.dom().contains(fm) && !st.barriers.dom().contains(em),
        TcSlotPhase::HalfInit => st.barriers.get(fm) == Some(phase::start(fm, 1nat))
            && st.barrier_init_owner.get(fm) == Some(0nat) && st.barrier_released.get(fm) == Some(
            false,
        ) && !st.barriers.dom().contains(em),
        TcSlotPhase::Empty { ep } => {
            &&& st.barriers.dom().contains(fm) && st.barriers.dom().contains(em)
            &&& st.barrier_init_owner.get(fm) == Some(0nat) && st.barrier_init_owner.get(em)
                == Some(0nat)
            &&& st.barrier_released.get(fm) == Some(released) && st.barrier_released.get(em)
                == Some(released)
            &&& st.barriers[fm].generation == ep && st.barriers[fm].expected == 1
            &&& st.barriers[fm].pending == 1 && st.barriers[fm].debt == 0
                && st.barriers[fm].observed
            &&& st.barriers[em].generation == ep && st.barriers[em].expected == n
            &&& st.barriers[em].pending == n && st.barriers[em].debt == 0
            &&& (ep == 0 ==> st.barriers[em].observed)
            &&& (ep > 0 ==> st.barrier_phase_vclock.dom().contains((em, (ep - 1) as nat))
                && st.barrier_phase_vclock[(em, (ep - 1) as nat)].len() == n
                && st.barrier_phase_tma.dom().contains((em, (ep - 1) as nat)) && tma_has_acquired(
                st.barrier_phase_tma[(em, (ep - 1) as nat)],
                fm,
                (ep - 1) as nat,
            ))
        },
        TcSlotPhase::Filling { ep, iter, issued, expect_done } => {
            &&& iter < ctx.num_iters() && tc_c_slot(geo.stages as nat, iter) == si
            &&& iter / (geo.stages as nat) == ep && issued <= (2 * geo.d_halves) as nat
            &&& st.barriers.dom().contains(fm) && st.barriers.dom().contains(em)
            &&& st.barrier_init_owner.get(fm) == Some(0nat) && st.barrier_init_owner.get(em)
                == Some(0nat)
            &&& st.barrier_released.get(fm) == Some(true) && st.barrier_released.get(em) == Some(
                true,
            )
            &&& st.barriers[fm].generation == ep && st.barriers[fm].expected == 1
                && st.barriers[fm].observed
            &&& st.barriers[fm].pending == (if expect_done {
                0nat
            } else {
                1nat
            })
            &&& st.barriers[fm].debt == (if expect_done {
                tc_pending_rem(st.pending_loads, fm) as int
            } else {
                (tc_pending_rem(st.pending_loads, fm) as int) - (issued * (
                geo.kv_half_bytes as nat)) as int
            })
            &&& tc_pending_rem(st.pending_loads, fm) <= issued * (geo.kv_half_bytes as nat)
            &&& (expect_done ==> issued == (2 * geo.d_halves) as nat && st.barriers[fm].debt > 0
                && st.barrier_phase_vclock.dom().contains((fm, ep))
                && st.barrier_phase_tma.dom().contains((fm, ep)))
            &&& st.barriers[em].generation == ep && st.barriers[em].expected == n
            &&& st.barriers[em].pending == n && st.barriers[em].debt == 0
                && st.barriers[em].observed
            &&& (ep > 0 ==> st.barrier_phase_vclock.dom().contains((em, (ep - 1) as nat))
                && st.barrier_phase_tma.dom().contains((em, (ep - 1) as nat)) && (forall|u: int|
                0 <= u < n ==> st.vclock[0][u] >= st.barrier_phase_vclock[(em, (ep - 1) as nat)][u])
                && tma_has_acquired(st.tma_acquired[0], fm, (ep - 1) as nat))
        },
        TcSlotPhase::Readable { ep, iter, arrived } => {
            &&& iter < ctx.num_iters() && tc_c_slot(geo.stages as nat, iter) == si
            &&& iter / (geo.stages as nat) == ep && arrived.len() == n
            &&& st.barriers.dom().contains(fm) && st.barriers.dom().contains(em)
            &&& st.barrier_init_owner.get(fm) == Some(0nat) && st.barrier_init_owner.get(em)
                == Some(0nat)
            &&& st.barrier_released.get(fm) == Some(true) && st.barrier_released.get(em) == Some(
                true,
            )
            &&& st.barriers[fm].generation == ep + 1 && st.barriers[fm].expected == 1
            &&& st.barriers[fm].pending == 1 && st.barriers[fm].debt == 0
            &&& st.barrier_phase_vclock.dom().contains((fm, ep))
            &&& st.barrier_phase_tma.dom().contains((fm, ep))
            &&& st.barriers[em].generation == ep && st.barriers[em].expected == n
                && st.barriers[em].observed
            &&& st.barriers[em].debt == 0 && st.barriers[em].pending == tc_unarrived_count(arrived)
            &&& (forall|t: int|
                0 <= t < n && #[trigger] arrived[t] ==> {
                    let key = (em, ep);
                    st.barrier_phase_vclock.dom().contains(key)
                        && st.barrier_phase_tma.dom().contains(key)
                        && st.barrier_phase_vclock[key].len() == n && tma_has_acquired(
                        st.barrier_phase_tma[key],
                        fm,
                        ep,
                    )
                })
        },
    }
}

/// Per-thread barrier visibility & cursor clause of `tc_inv_barriers`.
pub open spec fn tc_bar_thread_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let geo = ctx.geo();
    let qb = ctx.q_bar_addr();
    let gt = g.th[t];
    &&& (st.threads[t].pc > ctx.plan.pcs.bar0_pc as nat ==> barrier_visible_to(st, t, qb) && (
    forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        si < geo.stages ==> barrier_visible_to(st, t, ctx.full_bar_addr(si)) && barrier_visible_to(
            st,
            t,
            ctx.empty_bar_addr(si),
        )))
    &&& (gt.q_waited ==> st.consumer_cursor[t].get(qb) == Some(1nat) && tma_has_acquired(
        st.tma_acquired[t],
        qb,
        0nat,
    ))
    &&& (!gt.q_waited ==> !st.consumer_cursor[t].dom().contains(qb))
    &&& (forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        si < geo.stages ==> {
            let fm = ctx.full_bar_addr(si);
            let lap = gt.slot_laps[si as int];
            &&& (lap == 0 ==> !st.consumer_cursor[t].dom().contains(fm))
            &&& (lap > 0 ==> st.consumer_cursor[t].get(fm) == Some(lap) && tma_has_acquired(
                st.tma_acquired[t],
                fm,
                (lap - 1) as nat,
            ) && (st.barriers.dom().contains(fm) && st.barriers[fm].generation == lap
                ==> st.barriers[fm].observed))
        })
    &&& (t == 0 ==> forall|si: nat|
        #![trigger ctx.empty_bar_addr(si)]
        si < geo.stages ==> {
            let em = ctx.empty_bar_addr(si);
            let lap = gt.empty_laps[si as int];
            &&& (lap == 0 ==> !st.consumer_cursor[0].dom().contains(em))
            &&& (lap > 0 ==> st.consumer_cursor[0].get(em) == Some(lap))
        })
}

/// Clause 2: Barrier domain, `Phase` counts/gens/debts, release visibility, cursors, and vclocks.
#[verifier::opaque]
pub open spec fn tc_inv_barriers(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let qb = ctx.q_bar_addr();
    let released = st.threads[0].pc > (ctx.plan.pcs.bar0_pc - 2) as nat;
    &&& (forall|mb: int| #[trigger]
        st.barriers.dom().contains(mb) ==> {
            mb == qb || exists|si: nat|
                si < geo.stages && (mb == ctx.full_bar_addr(si) || mb == ctx.empty_bar_addr(si))
        })
    &&& match g.q_phase {
        TcQPhase::Uninit => !st.barriers.dom().contains(qb),
        TcQPhase::Init => st.barriers.get(qb) == Some(phase::start(qb, 1nat))
            && st.barrier_init_owner.get(qb) == Some(0nat) && st.barrier_released.get(qb) == Some(
            released,
        ),
        TcQPhase::Filling { issued, expect_done } => st.barriers.dom().contains(qb)
            && st.barrier_init_owner.get(qb) == Some(0nat) && st.barrier_released.get(qb) == Some(
            true,
        ) && st.barriers[qb].generation == 0 && st.barriers[qb].expected == 1
            && st.barriers[qb].observed && st.barriers[qb].pending == (if expect_done {
            0nat
        } else {
            1nat
        }) && st.barriers[qb].debt == (if expect_done {
            tc_pending_rem(st.pending_loads, qb) as int
        } else {
            (tc_pending_rem(st.pending_loads, qb) as int) - (issued * 8192nat) as int
        }) && tc_pending_rem(st.pending_loads, qb) <= issued * 8192nat && (expect_done ==> issued
            == (geo.n_wgs * geo.d_halves) as nat && st.barriers[qb].debt > 0
            && st.barrier_phase_vclock.dom().contains((qb, 0nat))
            && st.barrier_phase_tma.dom().contains((qb, 0nat))),
        TcQPhase::Ready | TcQPhase::ReusedForO => st.barriers.dom().contains(qb)
            && st.barrier_init_owner.get(qb) == Some(0nat) && st.barrier_released.get(qb) == Some(
            true,
        ) && st.barriers[qb].generation == 1 && st.barriers[qb].expected == 1
            && st.barriers[qb].pending == 1 && st.barriers[qb].debt == 0
            && st.barrier_phase_vclock.dom().contains((qb, 0nat))
            && st.barrier_phase_tma.dom().contains((qb, 0nat)),
    }
    &&& (forall|si: nat|
        #![trigger ctx.full_bar_addr(si)]
        #![trigger g.slots[si as int]]
        #![trigger tc_bar_slot_ok(ctx, st, g, si)]
        si < geo.stages ==> tc_bar_slot_ok(ctx, st, g, si))
    &&& (forall|t: int|
        #![trigger g.th[t]]
        #![trigger st.threads[t]]
        #![trigger tc_bar_thread_ok(ctx, st, g, t)]
        0 <= t < n ==> tc_bar_thread_ok(ctx, st, g, t))
}

/// Clause 3: Shared-memory contents, visibility clocks, Q/O reuse, KV slots, and Hopper `V_T`.
#[verifier::opaque]
pub open spec fn tc_inv_smem(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let geo = ctx.geo();
    let ab = ctx.arena_base();
    let n = ctx.n_threads();
    &&& (forall|a: int| #[trigger]
        st.smem.dom().contains(a) ==> ab <= a < ab + (geo.arena_bytes as int))
    &&& (forall|a: int| #[trigger]
        st.smem_unpublished_generic.dom().contains(a) ==> {
            let o = st.smem_unpublished_generic[a] as int;
            0 <= o < n && st.smem_last_write.dom().contains(a) && spec_smem_write_observed(st, o, a)
        })
    &&& (match g.q_phase {
        TcQPhase::Uninit | TcQPhase::Init => forall|a: int|
            ab <= a < ab + (geo.q_bytes as int) ==> #[trigger] tc_smem_fresh(st, a),
        TcQPhase::Ready => forall|w: int, dh: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int ==> #[trigger] tc_q_tile_ok(
                ctx,
                st,
                w,
                dh,
            ),
        TcQPhase::Filling { issued, .. } => forall|w: int, dh: int|
            #![trigger ctx.q_tile_addr(w, dh)]
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int ==> {
                let ord = w * (geo.d_halves as int) + dh;
                let base = ctx.q_tile_addr(w, dh);
                &&& (ord < issued as int && smem_free_of_pending_loads(st.pending_loads, base, 8192)
                    ==> tc_q_tile_ok(ctx, st, w, dh))
                &&& (ord >= issued as int ==> forall|a: int|
                    base <= a < base + 8192 ==> #[trigger] tc_smem_fresh(st, a))
            },
        TcQPhase::ReusedForO => true,
    })
    &&& (g.q_phase is ReusedForO ==> forall|w: int, dh: int, r: int, c: int|
        #![trigger tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c)]
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= r < 64 && 0 <= c < 64
            ==> {
            let gw = 4 * w + r / 16;
            let chunk_ord = dh * 4 + c / 16;
            let phys = tc_swz_half_addr(ctx.q_tile_addr(w, dh), r, c);
            if chunk_ord < g.epi.warps_done[gw] as int {
                let row = ctx.q_cta_row0() + 64 * w + r;
                let col = 64 * dh + c;
                &&& smem_halves(st.smem).dom().contains(phys)
                &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                    tc_out_ideal(ctx, row, col),
                )
                &&& tc_out_bf16_ok(ctx, row, col, smem_halves(st.smem)[phys])
                &&& (g.epi.bar1_done ==> smem_byte_readable(
                    st.vclock[0],
                    st.tma_acquired[0],
                    st,
                    phys,
                    true,
                ) && smem_byte_readable(st.vclock[0], st.tma_acquired[0], st, phys + 1, true))
            } else {
                forall|lane: int|
                    0 <= lane < 32 ==> {
                        smem_byte_writable(
                            #[trigger] st.vclock[32 * gw + lane],
                            st.tma_acquired[32 * gw + lane],
                            st,
                            phys,
                            false,
                        ) && smem_byte_writable(
                            st.vclock[32 * gw + lane],
                            st.tma_acquired[32 * gw + lane],
                            st,
                            phys + 1,
                            false,
                        )
                    }
            }
        })
    &&& (forall|si: nat|
        si < geo.stages ==> match #[trigger] g.slots[si as int] {
            TcSlotPhase::Uninit | TcSlotPhase::HalfInit => {
                let k0 = ctx.k_slot_addr(si, 0);
                forall|a: int|
                    k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int ==> #[trigger] tc_smem_fresh(
                        st,
                        a,
                    )
            },
            TcSlotPhase::Readable { ep, iter, arrived } => {
                &&& (forall|dh: int|
                    0 <= dh < geo.d_halves as int ==> #[trigger] tc_kv_tile_ok(
                        ctx,
                        st,
                        si,
                        dh,
                        false,
                        iter,
                        ep,
                    ) && tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep))
                &&& tc_slot_readable_reads_ok(ctx, st, si, ep, arrived)
            },
            TcSlotPhase::Empty { ep } => {
                let k0 = ctx.k_slot_addr(si, 0);
                forall|a: int|
                    k0 <= a < k0 + (2 * geo.kv_tile_bytes) as int
                        ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a)
            },
            TcSlotPhase::Filling { ep, iter, issued, .. } => forall|dh: int|
                #![trigger ctx.k_slot_addr(si, dh)]
                0 <= dh < geo.d_halves as int ==> {
                    let kb = ctx.k_slot_addr(si, dh);
                    let vb = ctx.v_slot_addr(si, dh);
                    let hb = geo.kv_half_bytes as int;
                    &&& (2 * dh < issued as int && smem_free_of_pending_loads(
                        st.pending_loads,
                        kb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, st, si, dh, false, iter, ep) && (forall|a: int|
                        kb <= a < kb + hb ==> !#[trigger] st.smem_last_reads.dom().contains(a)))
                    &&& (2 * dh >= issued as int ==> forall|a: int|
                        kb <= a < kb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
                    &&& (2 * dh + 1 < issued as int && smem_free_of_pending_loads(
                        st.pending_loads,
                        vb,
                        hb as nat,
                    ) ==> tc_kv_tile_ok(ctx, st, si, dh, true, iter, ep) && (forall|a: int|
                        vb <= a < vb + hb ==> !#[trigger] st.smem_last_reads.dom().contains(a)))
                    &&& (2 * dh + 1 >= issued as int ==> forall|a: int|
                        vb <= a < vb + hb ==> #[trigger] tc_slot_empty_byte_ok(ctx, st, si, ep, a))
                },
        })
    &&& (geo.backend == TcBackend::Wgmma ==> {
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
                    &&& smem_halves(st.smem).dom().contains(phys)
                    &&& smem_halves(st.smem)[phys] == h
                    &&& smem_ideal_typed(Storage::Bf16, st.smem_ideal, phys) == Some(
                        Cut::point(Storage::Bf16.decode(h as int)),
                    )
                    &&& (g.vt.ready ==> forall|t: int|
                        0 <= t < n && #[trigger] st.threads[t].pc
                            > ctx.plan.lp.vt_bar_post_pc as nat && g.th[t].iter == g.vt.iter
                            ==> smem_byte_readable(st.vclock[t], st.tma_acquired[t], st, phys, true)
                            && smem_byte_readable(
                            st.vclock[t],
                            st.tma_acquired[t],
                            st,
                            phys + 1,
                            true,
                        ))
                } else {
                    forall|lane: int|
                        0 <= lane < 32 ==> {
                            (st.threads[32 * gw + lane].pc >= ctx.plan.lp.vt_start_pc as nat
                                && st.threads[32 * gw + lane].pc < ctx.plan.lp.vt_fence_pc as nat
                                && g.th[32 * gw + lane].iter == g.vt.iter) ==> smem_byte_writable(
                                #[trigger] st.vclock[32 * gw + lane],
                                st.tma_acquired[32 * gw + lane],
                                st,
                                phys,
                                false,
                            ) && smem_byte_writable(
                                st.vclock[32 * gw + lane],
                                st.tma_acquired[32 * gw + lane],
                                st,
                                phys + 1,
                                false,
                            )
                        }
                }
            }
    })
}

/// Per-store predicate for `tc_inv_pending`.
pub open spec fn tc_pending_store_ok(ctx: TcCtaCtx, g: TcCtaGhost, ps: PendingTmaStore) -> bool {
    let geo = ctx.geo();
    &&& ps.issuer == 0 && ps.map_id == geo.o_map_id && ps.total_bytes == 8192
    &&& g.q_phase is ReusedForO && g.epi.bar1_done
    &&& (ps.group_id == if g.epi.stores_committed {
        Some(0nat)
    } else {
        None
    })
    &&& exists|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && ps.smem_addr
            == ctx.q_tile_addr(w, dh) && ps.coords == seq![
            64 * dh,
            ctx.q_cta_row0() + 64 * w,
            ctx.cta_head(),
            ctx.cta_batch(),
        ] && !g.epi.store_retired[w * (geo.d_halves as int) + dh] && ps.smem_read_done
            == g.epi.store_read[w * (geo.d_halves as int) + dh] && (ps.smem_read_done
            ==> ps.snapshot_bytes.len() == 4096 && ps.snapshot_ideals.len() == 4096 && (forall|
            k: int,
        |
            0 <= k < 4096 ==> {
                let row = ctx.q_cta_row0() + 64 * w + k / 64;
                let col = 64 * dh + k % 64;
                &&& (#[trigger] ps.snapshot_bytes[k]).len() == 2
                &&& ps.snapshot_ideals[k] == tc_out_ideal(ctx, row, col)
                &&& tc_out_bf16_ok(
                    ctx,
                    row,
                    col,
                    (ps.snapshot_bytes[k][0] + 256 * ps.snapshot_bytes[k][1]) as u16,
                )
            }))
}

/// Clause 4: Pending TMA loads/stores and pending WGMMAs with exact byte-debt and register-set closure.
#[verifier::opaque]
pub open spec fn tc_inv_pending(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let geo = ctx.geo();
    &&& (forall|i: int|
        0 <= i < st.pending_loads.len() ==> tc_pending_load_ok(
            ctx,
            g,
            #[trigger] st.pending_loads[i],
        ))
    &&& (forall|i: int, j: int|
        0 <= i < j < st.pending_loads.len() ==> !spans_overlap(
            #[trigger] st.pending_loads[i].smem_addr,
            st.pending_loads[i].total_bytes,
            #[trigger] st.pending_loads[j].smem_addr,
            st.pending_loads[j].total_bytes,
        ))
    &&& (forall|i: int|
        0 <= i < st.pending_stores.len() ==> tc_pending_store_ok(
            ctx,
            g,
            #[trigger] st.pending_stores[i],
        ))
    &&& (forall|i: int, j: int|
        0 <= i < j < st.pending_stores.len() ==> (#[trigger] st.pending_stores[i]).smem_addr != (
        #[trigger] st.pending_stores[j]).smem_addr)
    &&& (g.q_phase is ReusedForO ==> st.pending_loads.len() == 0)
    &&& (forall|ti: int|
        0 <= ti < (geo.n_wgs * geo.d_halves) as int && #[trigger] g.epi.store_retired[ti]
            ==> g.q_phase is ReusedForO)
    &&& st.next_bulk_group == (if g.epi.stores_committed {
        Map::empty().insert(0nat, 1nat)
    } else {
        Map::empty()
    })
    &&& (geo.backend == TcBackend::MmaSync ==> st.pending_wgmmas.len() == 0)
    &&& (forall|pi: int|
        0 <= pi < st.pending_wgmmas.len() ==> tc_pending_wgmma_ok(
            ctx,
            g,
            #[trigger] st.pending_wgmmas[pi],
        ))
}

/// Clause 5: Global memory events (`events[t]`) and `global_ideal` closure for retired 4D O tiles.
#[verifier::opaque]
pub open spec fn tc_inv_events(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let n = ctx.n_threads();
    let geo = ctx.geo();
    let sp = ctx.sp();
    let n_tiles = (geo.n_wgs * geo.d_halves) as int;
    &&& (forall|t: int| 1 <= t < n ==> (#[trigger] st.events[t]).len() == 0)
    &&& (forall|i: int|
        #![trigger st.events[0][i]]
        0 <= i < st.events[0].len() ==> {
            let e = st.events[0][i];
            &&& valid_event_data(e)
            &&& (!e.is_write ==> exists|rb: u32, rp: Shape|
                (rb == sp.q_buf || rb == sp.k_buf || rb == sp.v_buf) && readable_buffer(
                    &ctx.s,
                    rb as int,
                ) && event_at(&ctx.s, &ctx.inp, ctx.members()[0], e, rb, rp))
            &&& (e.is_write ==> exists|w: int, dh: int, k: int|
                0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= k < 4096
                    && g.epi.store_retired[w * (geo.d_halves as int) + dh] && i
                    == g.epi.store_ev_base[w * (geo.d_halves as int) + dh] + k && event_at(
                    &ctx.s,
                    &ctx.inp,
                    ctx.members()[0],
                    e,
                    sp.out_buf,
                    #[trigger] tc_out_pos(ctx, w, dh, k),
                ))
        })
    &&& (forall|w: int, dh: int|
        0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int ==> {
            #[trigger] g.epi.store_retired[w * (geo.d_halves as int) + dh] ==> {
                let base_i = g.epi.store_ev_base[w * (geo.d_halves as int) + dh];
                &&& 0 <= base_i && base_i + 4096 <= st.events[0].len()
                &&& (forall|k: int|
                    #![trigger st.events[0][base_i + k]]
                    0 <= k < 4096 ==> {
                        let e = st.events[0][base_i + k];
                        let row = ctx.q_cta_row0() + 64 * w + k / 64;
                        let col = 64 * dh + k % 64;
                        &&& e.is_write && e.width == 2 && e.bytes.len() == 2
                        &&& event_at(
                            &ctx.s,
                            &ctx.inp,
                            ctx.members()[0],
                            e,
                            sp.out_buf,
                            tc_out_pos(ctx, w, dh, k),
                        )
                        &&& tc_out_bf16_ok(ctx, row, col, (e.bytes[0] + 256 * e.bytes[1]) as u16)
                        &&& st.global_ideal.get(e.addr) == Some(tc_out_ideal(ctx, row, col))
                    })
            }
        })
    &&& (forall|a: int| #[trigger]
        st.global_ideal.dom().contains(a) ==> exists|w: int, dh: int, k: int|
            0 <= w < geo.n_wgs as int && 0 <= dh < geo.d_halves as int && 0 <= k < 4096
                && g.epi.store_retired[w * (geo.d_halves as int) + dh] && a == cell_address(
                &ctx.s,
                &ctx.inp,
                ctx.members()[0],
                sp.out_buf,
                #[trigger] tc_out_pos(ctx, w, dh, k),
            ))
}

} // verus!
